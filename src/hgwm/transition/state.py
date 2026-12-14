"""World-model state in real units, and the flows of one week. [DOC §3.2, §4.4]

All tensors may carry leading batch dims (ensemble members, candidate plans):
  on_hand   [..., N]       units in stock at the close of the week
  pipeline  [..., N, L]    units that WILL arrive 1..L weeks after the close of the
                           week (open purchase orders at their realised quantity and
                           arrival week, plus WIP of made components)
  backlog   aged buckets per finished SKU, see Backlog

Nothing here is learned; nothing is ever mutated in place.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch


class BookkeepingError(ValueError):
    """An input would break conservation (negative stock, lost units, bad lead time)."""


@dataclass(frozen=True)
class Backlog:
    """Open backlog by age (weeks since the shortfall) and fate.

    on_time / cancel / lump : [..., F, A] units created `age` weeks before the close
    release_in              : [..., F, A] weeks from the close until a lump is released
                              (meaningful only where lump > 0)

    Age orders the lots oldest-first, which is the shipping order.
    """
    on_time: torch.Tensor
    cancel: torch.Tensor
    lump: torch.Tensor
    release_in: torch.Tensor

    def total(self) -> torch.Tensor:                     # [..., F]
        return (self.on_time + self.cancel + self.lump).sum(dim=-1)

    def due_next_week(self) -> torch.Tensor:
        """Units allowed to ship next week (what tx_backlog calls open_due)."""
        lump_due = torch.where(self.release_in <= 1, self.lump, torch.zeros_like(self.lump))
        return (self.on_time + self.cancel + lump_due).sum(dim=-1)

    def deferred(self) -> torch.Tensor:
        return self.total() - self.due_next_week()

    @staticmethod
    def empty(batch: tuple[int, ...], n_finished: int, max_age: int,
              dtype: torch.dtype = torch.float64) -> "Backlog":
        z = torch.zeros(*batch, n_finished, max_age, dtype=dtype)
        return Backlog(z, z.clone(), z.clone(), z.clone())


@dataclass(frozen=True)
class WMState:
    on_hand: torch.Tensor          # [..., N]
    pipeline: torch.Tensor         # [..., N, L]
    backlog: Backlog

    @property
    def horizon(self) -> int:
        return self.pipeline.shape[-1]


@dataclass(frozen=True)
class WeekFlows:
    """Everything that moved in one week (all [..., N] unless noted)."""
    receipts: torch.Tensor          # arrivals: purchase orders + finished WIP
    started: torch.Tensor           # units put into production
    good: torch.Tensor              # good output (finished -> stock, components -> WIP)
    produced: torch.Tensor          # good finished goods into stock this week
    consumed: torch.Tensor          # components used
    shipped: torch.Tensor           # to customers (finished only)
    ordered: torch.Tensor           # purchase orders placed
    supplier_short: torch.Tensor    # ordered - what the supplier will deliver
    demand: torch.Tensor            # [..., F]
    new_backlog: torch.Tensor       # [..., F] this week's shortfall
    shipped_from_backlog: torch.Tensor  # [..., F]
    released_lump: torch.Tensor     # [..., F] lumps whose release week is this week
    cancelled: torch.Tensor         # [..., F]

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self)}
