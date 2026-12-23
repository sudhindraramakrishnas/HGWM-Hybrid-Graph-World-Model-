"""Arrival weeks of the purchase orders open at a rollout's start, from the supplier-delay operator.

Orders placed during the rollout get their delay from the delay operator. Orders already open at
the start were placed in the (recorded) past, so the operator can be run on them exactly as in
training: on the state and conditions of their placement week. At the start we also know an open
order has not arrived yet, so only the delays that put its arrival after the start week are kept,
re-weighted to sum to 1 (an order already more than 3 weeks overdue keeps the last class:
"3 or more" -> the week after the start at the earliest). The fill (short shipment) comes from the
same operator's fill output, with the model's fill noise if it has a noise file, as for new orders.

The odds are computed once per model copy (scripts/open_order_odds.py) and saved next to the
copies as open_order_odds.parquet: dataset, sku, week (placed), copy, p_-1 .. p_3, fill.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from hgwm.operators.heads import DELAY_CLASSES
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.state import WMState

ODDS_FILE = "open_order_odds.parquet"
PROB_COLUMNS = tuple(f"p_{d}" for d in DELAY_CLASSES)


@dataclass(frozen=True)
class OpenOrderOdds:
    """One dataset, one copy: delay-class odds and fill of each (sku, placement week)."""
    probs: Tensor          # [N, W, C] (NaN where no order was placed)
    fill: Tensor           # [N, W]
    first_week: int        # week of column 0

    @staticmethod
    def from_table(table: pd.DataFrame, skus: list[str], dataset: str, copy: int) -> "OpenOrderOdds":
        t = table[(table["dataset"] == dataset) & (table["copy"] == copy)]
        if t.empty:
            raise ValueError(f"no open-order odds for {dataset} copy {copy}")
        if t.duplicated(["sku", "week"]).any():
            raise ValueError("more than one order per item and week in the odds table")
        first, last = int(t["week"].min()), int(t["week"].max())
        probs = torch.full((len(skus), last - first + 1, len(DELAY_CLASSES)), float("nan"), dtype=DTYPE)
        fill = torch.full((len(skus), last - first + 1), float("nan"), dtype=DTYPE)
        pos = {s: i for i, s in enumerate(skus)}
        unknown = set(t["sku"]) - set(pos)
        if unknown:
            raise ValueError(f"odds for items not in the network: {sorted(unknown)[:5]}")
        i = torch.tensor(t["sku"].map(pos).to_numpy())
        j = torch.tensor(t["week"].to_numpy() - first)
        probs[i, j] = torch.tensor(t[list(PROB_COLUMNS)].to_numpy(np.float64), dtype=DTYPE)
        fill[i, j] = torch.tensor(t["fill"].to_numpy(np.float64), dtype=DTYPE)
        return OpenOrderOdds(probs, fill, first)

    def window(self, base_week: int, slots: int) -> tuple[Tensor, Tensor]:
        """Odds and fill of the order-book slots base_week .. base_week + slots - 1 ([N, S, C], [N, S])."""
        n, w, c = self.probs.shape
        probs = torch.full((n, slots, c), float("nan"), dtype=DTYPE)
        fill = torch.full((n, slots), float("nan"), dtype=DTYPE)
        lo, hi = max(base_week, self.first_week), min(base_week + slots, self.first_week + w)
        if hi > lo:
            probs[:, lo - base_week:hi - base_week] = self.probs[:, lo - self.first_week:hi - self.first_week]
            fill[:, lo - base_week:hi - base_week] = self.fill[:, lo - self.first_week:hi - self.first_week]
        return probs, fill


def load_odds(variant_dir: str | Path) -> pd.DataFrame:
    path = Path(variant_dir) / ODDS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/open_order_odds.py")
    return pd.read_parquet(path)


def still_possible(probs: Tensor, promised: Tensor, week: int) -> Tensor:
    """Odds of the delays that put arrival (promised + delay) after `week`, summing to 1."""
    values = torch.tensor(DELAY_CLASSES, dtype=DTYPE)
    ok = promised.unsqueeze(-1) + values > week
    kept = torch.where(ok, probs, torch.zeros_like(probs))
    total = kept.sum(-1, keepdim=True)
    last = torch.zeros_like(probs)
    last[..., -1] = 1.0                                     # overdue beyond every class: "3 or more"
    return torch.where(total > 0, kept / total.clamp_min(1e-300), last)


def sample_open_orders_operator(state: RolloutState, odds: OpenOrderOdds, bought: Tensor,
                                generator: torch.Generator | None = None, fill_noise=None,
                                gained: Tensor | None = None, u: Tensor | None = None) -> RolloutState:
    """Each path's arrival week and delivered quantity for the purchase orders open at the start.
    `bought` [N] bool; `fill_noise(pred, generator)` adds the model's fill noise (or None);
    `gained` [N, S]: weeks gained by expedites made before the start (HistoryWorld.expedited_by).
    The operator predicts the delay before any expedite, so an expedited order is due that much earlier.
    `u` [..., N, S]: the uniforms to use (linked delays, hgwm.transition.lateness_start)."""
    book, w = state.book, state.week
    probs, fill = odds.window(book.base_week, book.slots)
    known = ~torch.isnan(probs[..., 0])
    mask = book.open_at(w) & bought.view(-1, 1)
    missing = mask & ~known
    if bool(missing.any()):
        raise ValueError(f"{int(missing.sum())} open orders at week {w} have no odds")
    due = book.promised if gained is None else book.promised - gained
    p = still_possible(torch.nan_to_num(probs, nan=0.0), due, w)
    if u is None:
        u = torch.rand(book.qty.shape, generator=generator, dtype=DTYPE)
    idx = (p.cumsum(-1) < u.unsqueeze(-1)).sum(-1).clamp(max=len(DELAY_CLASSES) - 1)
    delay = torch.tensor(DELAY_CLASSES, dtype=DTYPE)[idx]
    f = torch.nan_to_num(fill, nan=1.0).expand(book.qty.shape)
    if fill_noise is not None:
        f = fill_noise(f, generator)
    arrival = torch.where(mask, (due + delay).clamp(min=w + 1), book.arrival)
    delivered = torch.where(mask, book.qty * f.clamp(0.0, 1.0), book.delivered)
    new = type(book)(book.base_week, book.qty, delivered, book.promised, arrival, book.exists)
    wm = WMState(state.wm.on_hand, new.physical(w, state.wm.horizon), state.wm.backlog)
    return replace(state, wm=wm, book=new)
