"""Replay a dataset's history through the fixed bookkeeping and compare with its ledger.

The realised quantities of every week (started units, yields, lead times,
orders, expedites, demand and customer fates) are fed in as the "operator
outputs". If the bookkeeping is exact, the replayed stock and backlog equal
tx_ledger / tx_backlog to the unit, every week, for every SKU.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch

from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.data.orders import PO_ID
from hgwm.transition.backlog import FATES
from hgwm.transition.network import WMNetwork
from hgwm.transition.state import Backlog, WeekFlows, WMState
from hgwm.transition.week import WeekInputs, bookkeeping_step

REQUIRED = ("tx_allocation", "tx_ledger", "tx_backlog", "tx_backlog_opening", "tx_production_orders",
            "tx_expedites", "calendar")
DTYPE = torch.float64


def lump_release_weeks(calendar: pd.DataFrame, min_wait: int = 2) -> dict[int, int]:
    """week -> the quarter-end week a lump created that week is released in (as the generator)."""
    ends = np.sort(calendar.groupby(["fiscal_year", "fiscal_quarter"])["week"].max().unique())
    last = int(calendar["week"].max())
    out = {}
    for t in calendar["week"]:
        later = ends[ends >= t + min_wait]
        out[int(t)] = int(later[0]) if later.size else last + min_wait
    return out


class HistoryReplay:
    """Builds the opening state and the per-week inputs from a dataset."""

    def __init__(self, ds: PilotDataset, net: WMNetwork, patience: Mapping[str, int],
                 horizon: int = 16, max_age: int = 60) -> None:
        missing = [t for t in REQUIRED if not ds.has(t)]
        if missing:
            raise DatasetError(f"history replay needs {missing}")
        self.ds, self.net, self.horizon, self.max_age = ds, net, horizon, max_age
        self.weeks = ds.weeks
        self.patience = torch.tensor([patience[s] for s in net.finished], dtype=DTYPE)
        self.release = lump_release_weeks(ds.table("calendar"))
        self._orders = self._order_arrivals()

    # ------------------------------------------------------------------ opening state
    def opening_state(self) -> WMState:
        n, idx = self.net.n, self.net.index
        led = self.ds.table("tx_ledger")
        first = led[led["week"] == self.weeks[0]].set_index("sku")["opening"]
        on_hand = torch.tensor([float(first[s]) for s in self.net.skus], dtype=DTYPE)
        pipeline = torch.zeros(n, self.horizon, dtype=DTYPE)
        t0 = self.weeks[0] - 1
        opening = self._orders[self._orders["week_placed"] <= t0]
        for r in opening.itertuples(index=False):
            pipeline[idx(r.sku), self._bucket(r.first_arrival - t0)] += r.qty_delivered
        for r in self._wip(lambda s: s <= t0).itertuples(index=False):
            pipeline[idx(r.sku), self._bucket(r.actual_completion_week - t0)] += r.qty_good
        return WMState(on_hand=on_hand, pipeline=pipeline, backlog=self._opening_backlog(t0))

    def _opening_backlog(self, t0: int) -> Backlog:
        b = Backlog.empty((), len(self.net.finished), self.max_age, DTYPE)
        parts = {f: getattr(b, f).clone() for f in ("on_time", "cancel", "lump", "release_in")}
        for r in self.ds.table("tx_backlog_opening").itertuples(index=False):
            f, age = self.net.finished.index(r.sku), t0 - int(r.created_week)
            if not 0 <= age < self.max_age:
                raise DatasetError(f"opening backlog lot of age {age} outside 0..{self.max_age - 1}")
            parts[r.disposition][f, age] += float(r.qty)
            if r.disposition == "lump":
                parts["release_in"][f, age] = float(r.due_week - t0)
        return Backlog(**parts)

    # ------------------------------------------------------------------ weekly inputs
    def inputs(self, t: int) -> WeekInputs:
        n, idx, L = self.net.n, self.net.index, self.horizon
        started, yld, wip_lead = (torch.zeros(n, dtype=DTYPE), torch.ones(n, dtype=DTYPE),
                                  torch.ones(n, dtype=DTYPE))
        alloc = self.ds.table("tx_allocation")
        prod = self.ds.table("tx_production")
        week = alloc[alloc["week"] == t].merge(prod[prod["week"] == t], on=["week", "sku", "line"])
        for r in week.itertuples(index=False):
            started[idx(r.sku)] = float(r.started)
            if r.started > 0:
                yld[idx(r.sku)] = float(r.actual) / float(r.started)
        for r in self._wip(lambda s: s == t).itertuples(index=False):
            wip_lead[idx(r.sku)] = float(r.actual_completion_week - t)

        ordered, fill, lead = torch.zeros(n, dtype=DTYPE), torch.ones(n, dtype=DTYPE), torch.ones(n, dtype=DTYPE)
        for r in self._orders[self._orders["week_placed"] == t].itertuples(index=False):
            ordered[idx(r.sku)] = float(r.qty_ordered)
            fill[idx(r.sku)] = r.qty_delivered / float(r.qty_ordered)
            lead[idx(r.sku)] = float(min(r.first_arrival - t, L))

        moves = torch.zeros(n, L, dtype=DTYPE)
        ex = self.ds.table("tx_expedites")
        delivered = self._orders.set_index(PO_ID)["qty_delivered"]
        for r in ex[ex["week"] == t].itertuples(index=False):
            moves[idx(r.sku), int(r.old_arrival_week) - t - 1] += float(delivered[r.po_id])

        return WeekInputs(started=started, yield_frac=yld, wip_lead=wip_lead, ordered=ordered,
                          fill_ratio=fill, order_lead=lead, expedite_moves=moves,
                          demand=self._demand(t), fate_split=self._fates(t),
                          lump_release_in=torch.full((len(self.net.finished),), float(self.release[t] - t),
                                                     dtype=DTYPE),
                          patience=self.patience, whole_units=True)

    def _demand(self, t: int) -> torch.Tensor:
        b = self.ds.table("tx_backlog")
        d = b[b["week"] == t].set_index("sku")["demand"]
        return torch.tensor([float(d.get(s, 0.0)) for s in self.net.finished], dtype=DTYPE)

    def _fates(self, t: int) -> torch.Tensor:
        b = self.ds.table("tx_backlog")
        fate = b[b["week"] == t].set_index("sku")["new_disposition"].fillna("")
        out = torch.zeros(len(self.net.finished), len(FATES), dtype=DTYPE)
        for i, s in enumerate(self.net.finished):
            out[i, FATES.index(fate.get(s, "") or "on_time")] = 1.0
        return out

    # ------------------------------------------------------------------ helpers
    def _order_arrivals(self) -> pd.DataFrame:
        """Every PO with the arrival week it had when placed (before any expedite)."""
        po = self.ds.table("tx_purchase_orders")
        gr = self.ds.table("tx_goods_receipts")[[PO_ID, "week_received", "qty_received"]]
        ex = self.ds.table("tx_expedites")[[PO_ID, "old_arrival_week"]]
        out = po.merge(gr, on=PO_ID, how="left").merge(ex, on=PO_ID, how="left")
        if out[PO_ID].duplicated().any() or po.duplicated(["sku", "week_placed"]).any():
            raise DatasetError("replay assumes one purchase order per SKU and week")
        beyond = max(self.weeks) + 1
        received = out["week_received"].fillna(np.maximum(out["promised_week"], beyond))
        out["first_arrival"] = out["old_arrival_week"].fillna(received).astype(int)
        out["qty_delivered"] = out["qty_received"].fillna(out["qty_ordered"]).astype(float)
        return out

    def _wip(self, start_filter) -> pd.DataFrame:
        po = self.ds.table("tx_production_orders")
        lots = po[po["start_week"].map(start_filter) & (po["qty_good"] > 0)]
        if lots.duplicated(["sku", "start_week"]).any():
            raise DatasetError("replay assumes one production lot per SKU and week")
        return lots

    def _bucket(self, weeks_ahead: int) -> int:
        if not 1 <= weeks_ahead <= self.horizon:
            raise DatasetError(f"arrival {weeks_ahead} weeks ahead is outside the pipeline horizon")
        return int(weeks_ahead) - 1


def run_replay(replay: HistoryReplay) -> list[tuple[int, WMState, WeekFlows]]:
    state, out = replay.opening_state(), []
    for t in replay.weeks:
        state, flows = bookkeeping_step(state, replay.inputs(t), replay.net)
        out.append((t, state, flows))
    return out


def compare_with_history(replay: HistoryReplay, results) -> pd.DataFrame:
    """Rows where the replay differs from tx_ledger / tx_backlog (empty when exact)."""
    net, ds = replay.net, replay.ds
    led = ds.table("tx_ledger").set_index(["week", "sku"])
    bl = ds.table("tx_backlog").set_index(["week", "sku"])
    rows = []
    for t, state, flows in results:
        for i, s in enumerate(net.skus):
            got = {"closing": state.on_hand[i], "receipts": flows.receipts[i], "produced": flows.produced[i],
                   "consumed": flows.consumed[i], "shipped": flows.shipped[i]}
            rows += _diffs(t, s, got, led.loc[(t, s)])
        due, deferred, total = state.backlog.due_next_week(), state.backlog.deferred(), state.backlog.total()
        for f, s in enumerate(net.finished):
            got = {"shipped_from_backlog": flows.shipped_from_backlog[f], "new_backlog": flows.new_backlog[f],
                   "released_lump": flows.released_lump[f], "cancelled": flows.cancelled[f],
                   "open_due": due[f], "open_deferred": deferred[f], "open_total": total[f]}
            rows += _diffs(t, s, got, bl.loc[(t, s)])
    return pd.DataFrame(rows, columns=["week", "sku", "field", "expected", "replayed"])


def _diffs(t: int, sku: str, got: Mapping[str, torch.Tensor], expected: pd.Series) -> list[tuple]:
    return [(t, sku, k, float(expected[k]), float(v)) for k, v in got.items()
            if abs(float(v) - float(expected[k])) > 1e-6]
