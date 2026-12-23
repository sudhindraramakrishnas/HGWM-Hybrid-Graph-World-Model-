"""A dataset's history as rollout states: the start point and the yardstick of a back-test.

`HistoryWorld` loads one dataset and gives:
  state_at(week)       the actual RolloutState at the close of `week` (bookkeeping state from
                       the exact replay; order book from the purchase-order / lot tables)
  exogenous(week)      the actual exogenous values of `week`
  schedule(weeks)      the decisions actually taken
  actual(week)         the replayed state and flows of `week` (what a rollout is scored on)
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hgwm.data.loader import PilotDataset, load_dataset
from hgwm.data.orders import PO_ID
from hgwm.datagen.config import load_generator_config
from hgwm.encoder.rebuild import TRAILING, RebuildContext
from hgwm.graph.build_graph import build_static_graph
from hgwm.graph.schema import NS, RES, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors, load_graph_tensors
from hgwm.operators.known import KnownTables
from hgwm.transition.inputs import ActionSchedule, WeekExogenous, exogenous_from_history
from hgwm.transition.network import build_wm_network
from hgwm.transition.replay import HistoryReplay, run_replay
from hgwm.transition.rollout_state import DTYPE, LOOKBACK, OrderBook, RolloutState
from hgwm.transition.state import WeekFlows, WMState
from hgwm.transition.week_operators import WeekValues


def customer_patience(config_path: str | Path) -> dict[str, int]:
    cfg = load_generator_config(config_path)
    return {sku: spec.patience_weeks for sku, spec in cfg.demand.backlog.items()}


class HistoryWorld:
    def __init__(self, ds: PilotDataset, tensors: GraphTensors, schema: NetworkSchema, patience: dict[str, int]):
        self.ds, self.tensors, self.schema = ds, tensors, schema
        self.graph = build_static_graph(ds, schema)
        self.net = build_wm_network(self.graph)
        self.replay = HistoryReplay(ds, self.net, patience)
        self.rc = RebuildContext.build(ds, self.graph, self.net, tensors, schema)
        self.known = KnownTables.from_dataset(ds)       # planned capacity, supplier records (6E)
        self._exo: dict[int, WeekExogenous] = {}

    @staticmethod
    def load(root: str | Path, name: str, schema: NetworkSchema, patience: dict[str, int],
             data_dir: str = "data") -> "HistoryWorld":
        """<root>/<data_dir>/<name>; graph tensors in artifacts/graph/<name> (data/) or
        artifacts/<data_dir>/graph/<name> (any other data folder)."""
        root = Path(root)
        arts = root / "artifacts" if data_dir == "data" else root / "artifacts" / data_dir
        graph = arts / "graph" / name
        return HistoryWorld(load_dataset(root / data_dir / name), load_graph_tensors(graph), schema, patience)

    @cached_property
    def _replayed(self) -> dict[int, tuple[WMState, WeekFlows]]:
        return {t: (s, f) for t, s, f in run_replay(self.replay)}

    def actual(self, week: int) -> tuple[WMState, WeekFlows]:
        return self._replayed[week]

    def exogenous(self, week: int) -> WeekExogenous:
        if week not in self._exo:
            self._exo[week] = exogenous_from_history(self.tensors, self.replay, week, self.known)
        return self._exo[week]

    def schedule(self, weeks) -> ActionSchedule:
        return ActionSchedule.from_history(self.ds, self.net, weeks)

    def por_schedule(self, made_week: int, horizon: int) -> ActionSchedule:
        """Follow the Supply POR made at `made_week` (decision D3)."""
        quote = WeekValues.of(self.exogenous(made_week), self.rc).quote
        bought = {s: int(round(float(quote[i]))) for i, s in enumerate(self.net.skus) if not bool(self.net.is_make[i])}
        return ActionSchedule.from_por(self.ds, self.net, made_week, bought, horizon)

    def constant_yield(self, last_week: int) -> torch.Tensor:
        """Mean recorded yield per SKU over weeks <= last_week (D6); 1 for bought SKUs."""
        y = self.ds.table("tx_yield")
        mean = y[y["week"] <= last_week].groupby("sku")["yield"].mean()
        return torch.tensor([float(mean.get(s, 1.0)) for s in self.net.skus], dtype=DTYPE)

    def _row(self, node_type: str, week: int, column: str) -> torch.Tensor:
        names = list(self.tensors.feature_names[node_type])
        v = self.tensors.x[node_type][self.tensors.week_position(week), :, names.index(column)]
        return torch.from_numpy(np.asarray(v, dtype=np.float64))

    def state_at(self, week: int, known_only: bool = False) -> RolloutState:
        """The actual state at the close of `week`.

        known_only=False: the full actual state, including when open orders and lots WILL
        arrive (what the replay knows; used to check a rollout against history).
        known_only=True: only what a planner knew at the close of `week` - open purchase
        orders are expected on their promised week (one week earlier if the planner has
        already expedited them; overdue: next week) in full, open lots on
        their planned completion. The back-test starts from this, so it does not see the
        future delays of orders already placed.
        """
        wm, _ = self.actual(week)
        book = self._book(week)
        if known_only:
            book, wm = _expected_arrivals(book, wm, week, self.expedited_by(week))
        trailing = torch.stack([self._row(SUP, week, c) for c in TRAILING], dim=-1)
        return RolloutState(week=week, wm=wm, book=book, trailing=trailing,
                            used=self._row(RES, week, "used"), yield_week=self._row(NS, week, "yield"),
                            observed=self.exogenous(week))

    def expedited_by(self, week: int) -> torch.Tensor:
        """[N, slots] weeks gained by expedites up to the close of `week`, on the slots of the order
        book at `week`. Only the fact of the expedite is read, never its arrival columns (they
        hold the true arrival week, which a planner does not know)."""
        base = week - LOOKBACK
        out = torch.zeros(self.net.n, LOOKBACK + 1, dtype=DTYPE)
        ex = self.ds.table("tx_expedites")
        placed = self.ds.table("tx_purchase_orders").set_index(PO_ID)["week_placed"]
        for r in ex[ex["week"] <= week].itertuples(index=False):
            slot = int(placed[getattr(r, PO_ID)]) - base
            if 0 <= slot <= LOOKBACK:
                out[self.net.index(r.sku), slot] += 1
        return out

    def _book(self, week: int) -> OrderBook:
        base, net = week - LOOKBACK, self.net
        book = OrderBook.empty((), net.n, base, LOOKBACK + 1)
        orders = self.replay._orders
        ex = self.ds.table("tx_expedites")
        done = ex[ex["week"] <= week].groupby(PO_ID).size()
        orders = orders[(orders["week_placed"] >= base) & (orders["week_placed"] <= week)]
        for r in orders.itertuples(index=False):
            moved = int(done.get(getattr(r, PO_ID), 0))
            book = _put(book, net.index(r.sku), int(r.week_placed), float(r.qty_ordered), float(r.qty_delivered),
                        float(r.promised_week), float(r.first_arrival - moved))
        lots = self.ds.table("tx_production_orders")
        lots = lots[(lots["start_week"] >= base) & (lots["start_week"] <= week) & (lots["qty_good"] > 0)]
        for r in lots.itertuples(index=False):
            i = net.index(r.sku)
            if bool(net.is_component_make[i]):
                book = _put(book, i, int(r.start_week), float(r.qty_good), float(r.qty_good),
                            float(r.planned_completion_week), float(r.actual_completion_week))
        return book


def _expected_arrivals(book: OrderBook, wm: WMState, week: int, gained: torch.Tensor) -> tuple[OrderBook, WMState]:
    """Replace the physical future of open orders / lots by the planner's expectation
    (`gained` [N, slots]: weeks gained by expedites already made)."""
    open_ = book.open_at(week)
    expected = OrderBook(book.base_week, book.qty, torch.where(open_, book.qty, book.delivered),
                         book.promised, torch.where(open_, (book.promised - gained).clamp(min=week + 1), book.arrival),
                         book.exists)
    return expected, WMState(wm.on_hand, expected.physical(week, wm.horizon), wm.backlog)


def _put(book: OrderBook, i: int, week: int, qty: float, delivered: float, promised: float, arrival: float) -> OrderBook:
    rows = torch.zeros(book.qty.shape[-2], dtype=torch.bool)
    rows[i] = True
    f = lambda v: torch.full(rows.shape, v, dtype=DTYPE)                         # noqa: E731
    return book.place(week, rows, f(qty), f(delivered), f(promised), f(arrival))


def history_frame(world: HistoryWorld, weeks) -> pd.DataFrame:
    """Actual stock / backlog / flows per week and SKU (for back-test scoring)."""
    net, rows = world.net, []
    for t in weeks:
        s, f = world.actual(t)
        backlog = torch.zeros(net.n, dtype=DTYPE).index_copy(0, net.finished_index, s.backlog.total())
        for i, sku in enumerate(net.skus):
            rows.append({"week": t, "sku": sku, "on_hand": float(s.on_hand[i]), "backlog": float(backlog[i]),
                         "in_transit": float(s.pipeline[i].sum()), "receipts": float(f.receipts[i]),
                         "started": float(f.started[i]), "shipped": float(f.shipped[i])})
    return pd.DataFrame(rows)
