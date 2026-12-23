"""The start state of a rollout with lateness (hgwm.operators.lateness), from what was known at the
close of the start week: how busy the lines have been, which purchase orders arrived late so far,
which are still open. Nothing dated after the start week is read.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from hgwm.operators.heads import DELAY_CLASSES
from hgwm.operators.lateness import HISTORY_WEEKS, Lateness, LotLateness, SeenOrders, shift_late, start_factors
from hgwm.transition.history import HistoryWorld
from hgwm.transition.open_order_odds import OpenOrderOdds, sample_open_orders_operator
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.state import WMState

FIRST_LATE = DELAY_CLASSES.index(1)


def line_loads(ds, lines) -> tuple[np.ndarray, np.ndarray]:
    """(weeks, [T, R] started / available capacity) from the capacity table."""
    cap = ds.table("tx_capacity")
    load = cap.assign(load=cap["used"] / cap["available_capacity"].clip(lower=1))
    wide = load.pivot(index="week", columns="line", values="load").reindex(columns=list(lines)).sort_index()
    return wide.index.to_numpy(), wide.to_numpy(float)


def line_memory(lots: LotLateness, busy: np.ndarray) -> np.ndarray:
    """[T + 1, R]: memory before each week (row t uses rows < t); the last row is after the last week."""
    out = np.zeros((len(busy) + 1, busy.shape[1]))
    for t in range(len(busy)):
        out[t + 1] = lots.decay * out[t] + (1 - lots.decay) * busy[t]
    return out


@dataclass(frozen=True)
class _Orders:
    sku: np.ndarray
    placed: np.ndarray
    promised: np.ndarray
    received: np.ndarray        # NaN: never received in the data
    expedites: dict             # row -> weeks of its expedites


class LatenessStart:
    def __init__(self, world: HistoryWorld, lateness: Lateness):
        self.world, self.lateness = world, lateness
        rc = world.rc
        self.sup = torch.where(rc.po_rows, rc.supplier_matrix.argmax(-1), torch.tensor(-1))
        ds, idx = world.ds, {s: i for i, s in enumerate(world.net.skus)}
        po = ds.table("tx_purchase_orders")
        got = ds.table("tx_goods_receipts").set_index("po_id")["week_received"]
        ex = ds.table("tx_expedites").groupby("po_id")["week"].apply(list).to_dict()
        self.orders = _Orders(po["sku"].map(idx).to_numpy(), po["week_placed"].to_numpy(int),
                              po["promised_week"].to_numpy(int), po["po_id"].map(got).to_numpy(float),
                              {r: ex[p] for r, p in enumerate(po["po_id"]) if p in ex})
        self.weeks, self.load = line_loads(ds, world.net.lines)

    # ------------------------------------------------------------------ purchase orders
    def seen(self, week: int, odds: OpenOrderOdds) -> SeenOrders:
        """What the orders of the last weeks tell about the suppliers at the close of `week`."""
        o, rows = self.orders, []
        for r in np.flatnonzero((o.placed <= week) & (o.placed > week - HISTORY_WEEKS)):
            j = o.placed[r] - odds.first_week
            if j < 0 or j >= odds.probs.shape[1] or bool(torch.isnan(odds.probs[o.sku[r], j, 0])):
                continue
            cdf = np.concatenate([[0.0], odds.probs[o.sku[r], j].cumsum(-1).clamp(max=1.0).numpy()])
            gained = sum(w <= week for w in o.expedites.get(r, ()))
            if o.received[r] <= week:                                    # arrived: its delay is known
                delay = int(np.clip(o.received[r] + gained - o.promised[r], DELAY_CLASSES[0], DELAY_CLASSES[-1]))
                c = DELAY_CLASSES.index(delay)
                low, high = (0.0, cdf[FIRST_LATE]) if delay <= 0 else (cdf[c], cdf[c + 1])
            else:                                                        # open: not arrived yet
                low, high = self._floor(cdf, week - (o.promised[r] - gained)), 1.0
            rows.append((int(self.sup[o.sku[r]]), week - o.placed[r], low, high))
        a = np.array(rows, dtype=float).reshape(-1, 4)
        return SeenOrders(a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2], a[:, 3])

    @staticmethod
    def _floor(cdf: np.ndarray, overdue: int) -> float:
        """u below this means a delay of `overdue` weeks or less, ruled out for an open order."""
        ruled_out = sum(d <= overdue for d in DELAY_CLASSES)
        return float(cdf[min(ruled_out, len(DELAY_CLASSES) - 1)])

    def _linked(self, state: RolloutState, odds: OpenOrderOdds, gained: Tensor, generator) -> tuple[Tensor, Tensor]:
        """(u for the open orders [B, N, S] on the odds of delays still possible, patch at the start [B, n_sup])."""
        patches, book, w = self.lateness.patches, state.book, state.week
        z = start_factors(patches, self.seen(w, odds), self.world.rc.supplier_matrix.shape[1], state.batch[0], generator)
        probs = torch.nan_to_num(odds.window(book.base_week, book.slots)[0], nan=0.0)
        cdf = torch.cat([torch.zeros_like(probs[..., :1]), probs.cumsum(-1)], dim=-1).clamp(max=1.0)      # [N, S, C+1]
        overdue = w - (book.promised[0] - gained)
        ruled_out = (torch.tensor(DELAY_CLASSES, dtype=DTYPE) <= overdue.unsqueeze(-1)).sum(-1).clamp(max=len(DELAY_CLASSES) - 1)
        low = cdf.gather(-1, ruled_out.unsqueeze(-1)).squeeze(-1).clamp(max=1 - 1e-6)
        age = (w - book.start_weeks()).long().clamp(0, HISTORY_WEEKS - 1)
        zz = z[:, self.sup.clamp(min=0)][:, :, age]                                                        # [B, N, S]
        u = patches.uniform(zz, generator, low.expand(zz.shape))
        return ((u - low) / (1 - low)).clamp(0.0, 1.0), z[..., 0]

    # ------------------------------------------------------------------ lots in process
    def _late_lots(self, state: RolloutState, generator, copy: int) -> RolloutState:
        lots, w, book, net = self.lateness.lots, state.week, state.book, self.world.net
        keep = self.weeks <= w
        busy = (self.load[keep] >= lots.threshold).astype(float)
        memory = line_memory(lots, busy)
        p_line = lots.probability(torch.from_numpy(busy), torch.from_numpy(memory[:-1]), copy)             # [T, R]
        p = torch.zeros(net.n, book.slots, dtype=DTYPE)
        starts = book.start_weeks().long()
        first = int(self.weeks[0])
        ok = (starts >= first) & (starts <= w)
        p[:, ok] = net.line_of.to(DTYPE) @ p_line[starts[ok] - first].T
        due_later = book.open_at(w) & net.is_component_make.view(-1, 1) & (book.promised > w)
        late = due_later & (torch.rand(book.qty.shape, generator=generator, dtype=DTYPE) < p)
        new = type(book)(book.base_week, book.qty, book.delivered, book.promised,
                         torch.where(late, book.arrival + lots.extra_weeks, book.arrival), book.exists)
        wm = WMState(state.wm.on_hand, new.physical(w, state.wm.horizon), state.wm.backlog)
        mem = torch.from_numpy(memory[-1]).to(DTYPE).expand(*state.batch, memory.shape[1])
        return replace(state, book=new, wm=wm, line_memory=mem)

    # ------------------------------------------------------------------
    def prepare(self, state: RolloutState, odds: OpenOrderOdds, generator, fill_noise, copy: int) -> RolloutState:
        """Per-path start (batched `state` with the planner's expected arrivals)."""
        late = self.lateness
        odds = replace(odds, probs=shift_late(odds.probs, late.late_shift, FIRST_LATE))
        gained = self.world.expedited_by(state.week)
        u, patch = self._linked(state, odds, gained, generator) if late.patches is not None else (None, None)
        out = sample_open_orders_operator(state, odds, self.world.rc.po_rows, generator, fill_noise, gained, u)
        out = replace(out, supplier_patch=patch)
        return self._late_lots(out, generator, copy) if late.lots is not None else out
