"""E1: a planning policy as a set of knobs on the generator's own planning rules.

The same knobs drive the generator (true state) and the world model's planner (its predicted
state), so both sides make decisions with one rule. `None` everywhere = the logged behaviour.

  safety_stock_mult     x safety stock of bought parts (made items keep theirs)
  order_size_mult       x economic order quantity
  review_weeks          purchase orders are considered every n weeks (from `anchor_week`)
  expedite_rule         logged: the generator's rule (acts with probability 0.4)
                        cover:  expedite when weeks of cover < expedite_cover_weeks (always acts)
  allocation_rule       how scarce material is shared between products on a line group:
                        logged_priority | proportional | tenders_first | oldest_backlog_first
Expediting brings one existing order forward by exactly one week (docs/policies_e1.xlsx).
"""
from __future__ import annotations

from dataclasses import dataclass

EXPEDITE_RULES = ("logged", "cover")
ALLOCATION_RULES = ("logged_priority", "proportional", "tenders_first", "oldest_backlog_first")
TENDER_WEIGHT = 1e6          # tenders_first: solar pumps' weight, others share in proportion


@dataclass(frozen=True)
class PolicyRule:
    policy_id: str = "P00"
    safety_stock_mult: float = 1.0
    order_size_mult: float = 1.0
    review_weeks: int = 1
    expedite_rule: str = "logged"
    expedite_cover_weeks: float | None = None
    allocation_rule: str = "logged_priority"
    anchor_week: int = 0                     # review weeks are counted from here (the start week)

    def __post_init__(self) -> None:
        if self.safety_stock_mult < 0 or self.order_size_mult <= 0:
            raise ValueError(f"{self.policy_id}: multipliers must be positive")
        if self.review_weeks < 1:
            raise ValueError(f"{self.policy_id}: review_weeks must be >= 1")
        if self.expedite_rule not in EXPEDITE_RULES:
            raise ValueError(f"{self.policy_id}: unknown expedite_rule {self.expedite_rule!r}")
        if self.expedite_rule == "cover" and self.expedite_cover_weeks is None:
            raise ValueError(f"{self.policy_id}: the cover rule needs expedite_cover_weeks")
        if self.allocation_rule not in ALLOCATION_RULES:
            raise ValueError(f"{self.policy_id}: unknown allocation_rule {self.allocation_rule!r}")

    def orders_this_week(self, t: int) -> bool:
        return (t - self.anchor_week) % self.review_weeks == 0


def allocation_weights(rule: str, plan: dict[str, int], logged: dict[str, float], solar: frozenset[str],
                       oldest_age: dict[str, int], finished: frozenset[str]) -> dict[str, float]:
    """Rationing weight per product (higher = served first in the water-fill).

    Made parts (not finished) share in proportion under tenders_first and oldest_backlog_first."""
    if rule == "logged_priority":
        return dict(logged)
    prop = {p: max(float(q), 1.0) for p, q in plan.items()}
    if rule == "proportional":
        return prop
    if rule == "tenders_first":
        return {p: prop[p] * (TENDER_WEIGHT if p in solar else 1.0) for p in plan}
    if rule == "oldest_backlog_first":
        return {p: prop[p] * (1.0 + oldest_age.get(p, 0)) ** 4 if p in finished else prop[p] for p in plan}
    raise ValueError(f"unknown allocation rule {rule!r}")
