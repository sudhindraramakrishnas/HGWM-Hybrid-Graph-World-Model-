"""The world model's state during a rollout: bookkeeping state + order book + short memory.

`WMState` (Phase 4) is the PHYSICAL view: stock, backlog by age, and what will arrive in
each future week. The encoder reads the PLANNER's view, which needs more (decision D1):

  OrderBook   one slot per (SKU, start week): a purchase order (bought SKUs) or a made-
              component production lot. Holds the ordered / good quantity, what will
              actually arrive, the promised (planned) week and the physical arrival week.
              Planner view  = open quantity by promised week (overdue -> bucket 1).
              Physical view = deliverable quantity by arrival week (= WMState.pipeline).
  trailing    last trailing-window supplier lead time / fill / OTIF (kept when a window
              has no receipts, as the ETL forward-fills)
  used        capacity used per line in the state's week
  yield_week  the yield feature of the state's week
  observed    the exogenous values observed in the state's week (the encoder reads them)

All tensors may carry leading batch dimensions [...] (ensemble members x samples).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

import torch
from torch import Tensor

from hgwm.transition.inputs import WeekExogenous
from hgwm.transition.state import Backlog, WMState

DTYPE = torch.float64
LOOKBACK = 30          # book slots kept before the start week (open orders, trailing window)


@dataclass(frozen=True)
class OrderBook:
    base_week: int          # start week of slot 0
    qty: Tensor             # [..., N, S] ordered (PO) or good (lot) quantity
    delivered: Tensor       # [..., N, S] what will arrive
    promised: Tensor        # [..., N, S] promised week (PO) / planned completion (lot)
    arrival: Tensor         # [..., N, S] physical arrival week (after expedites)
    exists: Tensor          # [..., N, S] bool

    @staticmethod
    def empty(batch: tuple[int, ...], n: int, base_week: int, slots: int) -> "OrderBook":
        z = torch.zeros(*batch, n, slots, dtype=DTYPE)
        return OrderBook(base_week, z, z.clone(), z.clone(), z.clone(), torch.zeros(*batch, n, slots, dtype=torch.bool))

    @property
    def slots(self) -> int:
        return self.qty.shape[-1]

    def start_weeks(self) -> Tensor:
        return torch.arange(self.slots, dtype=DTYPE) + self.base_week

    def open_at(self, week: int) -> Tensor:
        """Placed / started by `week` and not yet arrived at its close."""
        return self.exists & (self.start_weeks() <= week) & (self.arrival > week)

    def planner_buckets(self, week: int, n_buckets: int, rows: Tensor | None = None) -> Tensor:
        """[..., N, n_buckets]: open quantity by promised week, k = clip(promised - week, 1, n)."""
        open_ = self.open_at(week) if rows is None else self.open_at(week) & rows.unsqueeze(-1)
        k = (self.promised - week).clamp(1, n_buckets).long() - 1
        onehot = torch.nn.functional.one_hot(k, n_buckets).to(DTYPE)
        return (onehot * torch.where(open_, self.qty, torch.zeros_like(self.qty)).unsqueeze(-1)).sum(-2)

    def physical(self, week: int, horizon: int) -> Tensor:
        """[..., N, horizon]: deliverable quantity by arrival week (bucket j = week + j + 1)."""
        ahead = self.arrival - week
        ok = self.open_at(week) & (ahead >= 1) & (ahead <= horizon)
        k = ahead.clamp(1, horizon).long() - 1
        onehot = torch.nn.functional.one_hot(k, horizon).to(DTYPE)
        return (onehot * torch.where(ok, self.delivered, torch.zeros_like(self.delivered)).unsqueeze(-1)).sum(-2)

    def slot(self, week: int) -> int:
        s = week - self.base_week
        if s < 0:
            raise ValueError(f"week {week} is before the order book's first slot ({self.base_week})")
        return s

    def grow(self, week: int) -> "OrderBook":
        """Ensure a slot exists for `week`."""
        extra = self.slot(week) + 1 - self.slots
        if extra <= 0:
            return self
        pad = lambda t: torch.cat([t, torch.zeros(*t.shape[:-1], extra, dtype=t.dtype)], dim=-1)   # noqa: E731
        return OrderBook(self.base_week, pad(self.qty), pad(self.delivered), pad(self.promised),
                         pad(self.arrival), pad(self.exists))

    def place(self, week: int, rows: Tensor, qty: Tensor, delivered: Tensor, promised: Tensor,
              arrival: Tensor) -> "OrderBook":
        """New orders / lots started in `week` for the rows where `rows` (bool [..., N]) is set."""
        book = self.grow(week)
        s = book.slot(week)

        def put(field: Tensor, value: Tensor) -> Tensor:
            out = field.clone()
            out[..., s] = torch.where(rows, value.to(field.dtype), field[..., s])
            return out
        return OrderBook(book.base_week, put(book.qty, qty), put(book.delivered, delivered),
                         put(book.promised, promised), put(book.arrival, arrival), put(book.exists, rows))

    def expedite(self, mask: Tensor) -> "OrderBook":
        """Pull the masked slots' arrival one week earlier."""
        return replace(self, arrival=torch.where(mask, self.arrival - 1, self.arrival))


@dataclass(frozen=True)
class RolloutState:
    week: int                   # the state is at the close of this week
    wm: WMState
    book: OrderBook
    trailing: Tensor            # [..., n_sup, 3] lead time, fill rate, OTIF (trailing window)
    used: Tensor                # [..., R] capacity used in `week`
    yield_week: Tensor          # [..., N] yield feature of `week`
    observed: WeekExogenous     # exogenous values of `week` (unbatched)
    # E1 closed loop: node type -> {column: [..., n_t]} values the planner set for this state
    # (its plans in force and safety stock); they replace the observed / logged-plan columns
    overrides: Mapping[str, Mapping[str, Tensor]] = MappingProxyType({})
    # lateness (hgwm.operators.lateness), None when not used
    line_memory: Tensor | None = None      # [..., R] how busy each line has been
    supplier_patch: Tensor | None = None   # [..., n_sup] each supplier's hidden good / bad patch

    @property
    def batch(self) -> tuple[int, ...]:
        return tuple(self.wm.on_hand.shape[:-1])


def expand_state(state: RolloutState, size: int) -> RolloutState:
    """Add a leading batch dimension of `size` (copies of one state)."""
    if state.batch:
        raise ValueError("expand_state expects an unbatched state")
    e = lambda t: t.unsqueeze(0).expand(size, *t.shape).clone()                       # noqa: E731
    b = state.wm.backlog
    wm = WMState(e(state.wm.on_hand), e(state.wm.pipeline),
                 Backlog(e(b.on_time), e(b.cancel), e(b.lump), e(b.release_in)))
    k = state.book
    book = OrderBook(k.base_week, e(k.qty), e(k.delivered), e(k.promised), e(k.arrival), e(k.exists))
    return RolloutState(state.week, wm, book, e(state.trailing), e(state.used), e(state.yield_week),
                        state.observed)


def trailing_supplier(book: OrderBook, week: int, window: int, supplier_matrix: Tensor,
                      po_rows: Tensor, previous: Tensor) -> Tensor:
    """Trailing lead time, fill rate and OTIF over receipts in weeks week-window+1 .. week.

    supplier_matrix [N, n_sup] maps each bought SKU to its supplier; suppliers with no
    receipts in the window keep `previous` (the ETL's forward fill).
    """
    starts = book.start_weeks()
    got = book.exists & po_rows.unsqueeze(-1) & (book.arrival >= week - window + 1) & (book.arrival <= week)
    zero = torch.zeros_like(book.qty)
    w = lambda v: torch.where(got, v, zero).sum(-1) @ supplier_matrix                # noqa: E731
    n = w(torch.ones_like(book.qty))
    lt_sum = w(book.arrival - starts)
    received, ordered = w(book.delivered), w(book.qty)
    hits = w(((book.arrival <= book.promised) & (book.delivered >= book.qty - 1e-9)).to(DTYPE))
    lt = torch.where(n > 0, lt_sum / n.clamp_min(1), previous[..., 0])
    fill = torch.where(ordered > 0, received / ordered.clamp_min(1e-9), previous[..., 1])
    otif = torch.where(n > 0, hits / n.clamp_min(1), previous[..., 2])
    return torch.stack([lt, fill, otif], dim=-1)
