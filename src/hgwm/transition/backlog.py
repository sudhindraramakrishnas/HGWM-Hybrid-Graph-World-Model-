"""Ship finished goods and settle the backlog. [DOC §4.4 "Balance settlement"]

Customer behaviour is an exogenous input (approved decision 1): each week's
shortfall is split over three fates —
  on_time  ships as soon as stock allows, from next week
  cancel   ships if stock allows within `patience` weeks, otherwise it is lost
  lump     waits for a release week (quarter end), then ships as soon as stock allows
History uses the realised fates (one-hot); planning scenarios use a seasonal mix.

Order within a week (as in the generator): due backlog ships oldest first, then
this week's demand, the shortfall becomes a new age-0 lot, then expired cancel
lots are dropped. With every shortfall marked on_time this is exactly
B' = max(0, B + d - ship).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hgwm.transition.bookkeeping import TOL, _check, assert_conserved
from hgwm.transition.state import Backlog, BookkeepingError

FATES = ("on_time", "cancel", "lump")


@dataclass(frozen=True)
class SettleResult:
    on_hand_finished: torch.Tensor     # [..., F]
    backlog: Backlog
    shipped: torch.Tensor              # [..., F] total shipped this week
    shipped_from_backlog: torch.Tensor
    new_backlog: torch.Tensor          # this week's shortfall
    released_lump: torch.Tensor
    cancelled: torch.Tensor


def age_backlog(b: Backlog) -> Backlog:
    """New week: every lot is one week older and one week closer to its release."""
    oldest = (b.on_time + b.cancel + b.lump)[..., -1]
    if bool(torch.any(oldest.abs() > TOL)):
        raise BookkeepingError("backlog older than the tracked age range; raise max_age")

    def shift(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(x[..., :1]), x[..., :-1]], dim=-1)

    return Backlog(shift(b.on_time), shift(b.cancel), shift(b.lump), shift(b.release_in) - 1)


def settle_balance(stock: torch.Tensor, backlog: Backlog, demand: torch.Tensor,
                   fate_split: torch.Tensor, release_in: torch.Tensor,
                   patience: torch.Tensor) -> SettleResult:
    """One week of shipping for the finished SKUs.

    stock       [..., F] finished goods available to ship (after production)
    backlog     open lots at the close of LAST week
    demand      [..., F] this week's demand
    fate_split  [..., F, 3] share of a shortfall that is on_time / cancel / lump (sums to 1)
    release_in  [..., F] weeks until a lump created this week is released (>= 1)
    patience    [F] weeks a cancel-fate lot waits before it is lost
    """
    _check((stock >= -TOL) & (demand >= -TOL), "stock and demand must be non-negative")
    _check((fate_split >= -TOL).all(dim=-1) & ((fate_split.sum(dim=-1) - 1).abs() <= 1e-6),
           "fate_split must be non-negative and sum to 1")
    opening_total = backlog.total()
    b = age_backlog(backlog)
    released = torch.where(b.release_in.abs() <= TOL, b.lump, torch.zeros_like(b.lump)).sum(dim=-1)

    b, from_backlog = _ship_due(b, stock)
    remaining = stock - from_backlog
    current = torch.minimum(remaining, demand)
    shortfall = demand - current
    b = _add_lot(b, shortfall, fate_split, release_in)
    b, cancelled = _cancel_expired(b, patience)

    shipped = from_backlog + current
    assert_conserved(opening_total + demand - shipped - cancelled - b.total(), "backlog")
    return SettleResult(stock - shipped, b, shipped, from_backlog, shortfall, released, cancelled)


def _ship_due(b: Backlog, stock: torch.Tensor) -> tuple[Backlog, torch.Tensor]:
    """Ship due lots oldest first (highest age first) while stock lasts."""
    lump_due = torch.where(b.release_in <= TOL, b.lump, torch.zeros_like(b.lump))
    due = b.on_time + b.cancel + lump_due                                  # [..., F, A]
    older = torch.flip(torch.cumsum(torch.flip(due, [-1]), dim=-1), [-1]) - due  # due in older lots
    ship = torch.minimum(due, (stock.unsqueeze(-1) - older).clamp_min(0))
    frac = torch.where(due > TOL, ship / due.clamp_min(TOL), torch.zeros_like(due))
    keep = 1 - frac
    is_due_lump = b.release_in <= TOL
    out = Backlog(b.on_time * keep, b.cancel * keep,
                  torch.where(is_due_lump, b.lump * keep, b.lump), b.release_in)
    return out, ship.sum(dim=-1)


def _add_lot(b: Backlog, shortfall: torch.Tensor, split: torch.Tensor, release_in: torch.Tensor) -> Backlog:
    def put(x: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return torch.cat([value.unsqueeze(-1), x[..., 1:]], dim=-1)

    has_lump = split[..., 2] * shortfall > TOL
    _check(~has_lump | (release_in >= 1), "a lump must be released at least one week later")
    return Backlog(put(b.on_time, shortfall * split[..., 0]), put(b.cancel, shortfall * split[..., 1]),
                   put(b.lump, shortfall * split[..., 2]), put(b.release_in, release_in.to(b.release_in.dtype)))


def _cancel_expired(b: Backlog, patience: torch.Tensor) -> tuple[Backlog, torch.Tensor]:
    ages = torch.arange(b.cancel.shape[-1], dtype=b.cancel.dtype)
    expired = ages >= patience.to(b.cancel.dtype).unsqueeze(-1)              # [F, A]
    cancelled = torch.where(expired, b.cancel, torch.zeros_like(b.cancel)).sum(dim=-1)
    return Backlog(b.on_time, torch.where(expired, torch.zeros_like(b.cancel), b.cancel),
                   b.lump, b.release_in), cancelled
