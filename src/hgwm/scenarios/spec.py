"""Phase 6F.7: what-if scenarios, written as generator events.

A scenario is the last week of known history (`start`) plus one or more changes. Each change is a
generator `Event`, so the same object drives both sides of the test:
  - ground truth: the generator re-runs the seed with the event added (generate_seed(extra_events=));
  - model side:   hgwm.scenarios.apply turns it into edited weekly inputs and operator overrides.

Changes must begin after `start` (and be announced after it), so history up to `start` is the same
with and without the scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

from hgwm.datagen.events import Event, describe, with_announcement

SUPPORTED = ("line_outage", "lead_time_requote", "lead_time_drift", "delivery_delay", "supply_short", "demand_spike",
             "demand_dip")


@dataclass(frozen=True)
class Scenario:
    name: str
    start: int                      # last week of known history; the rollout starts from its close
    events: tuple[Event, ...]

    def __post_init__(self):
        if not self.events:
            raise ValueError(f"scenario {self.name!r} has no changes")
        for e in self.events:
            if e.type not in SUPPORTED:
                raise ValueError(f"scenario {self.name!r}: unsupported change {e.type!r} (use one of {SUPPORTED})")
            if e.week_end < e.week_start:
                raise ValueError(f"scenario {self.name!r}: {e.type} ends before it starts")
            first_known = e.week_start - e.announced_weeks
            if first_known <= self.start:
                raise ValueError(f"scenario {self.name!r}: {e.type} is felt or announced in week {first_known}, "
                                 f"not after the start week {self.start}")

    @property
    def first_week(self) -> int:
        return min(e.week_start for e in self.events)

    def describe(self) -> str:
        return f"{self.name} (start {self.start}): " + "; ".join(e.description for e in self.events)


def _event(kind: str, targets, first_week: int, weeks: int, magnitude: float, announced: int = 0) -> Event:
    if weeks < 1:
        raise ValueError("a change lasts at least one week")
    if announced < 0:
        raise ValueError("announced weeks must be >= 0")
    targets = (targets,) if isinstance(targets, str) else tuple(targets)
    if not targets:
        raise ValueError(f"{kind} needs at least one target")
    desc = with_announcement(describe(kind, targets, magnitude, "flat"), announced)
    return Event(kind, first_week, first_week + weeks - 1, targets, float(magnitude), "flat", desc, announced)


def line_outage(lines, first_week: int, weeks: int, share_lost: float, announced: int = 0) -> Event:
    """Lines lose `share_lost` (0..1] of their capacity for `weeks` weeks."""
    if not 0 < share_lost <= 1:
        raise ValueError("share of capacity lost must be in (0, 1]")
    return _event("line_outage", lines, first_week, weeks, share_lost, announced)


def late_deliveries(suppliers, first_week: int, weeks: int, extra_weeks: int) -> Event:
    """Orders placed with the suppliers in these weeks arrive `extra_weeks` later than quoted."""
    if extra_weeks < 1:
        raise ValueError("extra weeks late must be >= 1")
    return _event("lead_time_drift", suppliers, first_week, weeks, int(extra_weeks))


def supplier_delay(suppliers, first_week: int, weeks: int, extra_weeks: int) -> Event:
    """Every delivery from the suppliers due to arrive in these weeks - orders already open or placed
    later - arrives `extra_weeks` late (never early): arrival = max(expected, promised) + extra."""
    if extra_weeks < 1:
        raise ValueError("extra weeks late must be >= 1")
    return _event("delivery_delay", suppliers, first_week, weeks, int(extra_weeks))


def requote(suppliers, first_week: int, weeks: int, extra_weeks: int) -> Event:
    """The suppliers quote `extra_weeks` more lead time (known to planners)."""
    if extra_weeks < 1:
        raise ValueError("extra quoted weeks must be >= 1")
    return _event("lead_time_requote", suppliers, first_week, weeks, int(extra_weeks))


def supply_short(suppliers, first_week: int, weeks: int, availability: float) -> Event:
    """Orders placed in these weeks are filled to at most `availability` (0..1)."""
    if not 0 <= availability < 1:
        raise ValueError("availability must be in [0, 1)")
    return _event("supply_short", suppliers, first_week, weeks, availability)


def demand_change(skus, first_week: int, weeks: int, share: float, announced: int = 0) -> Event:
    """Demand of the finished SKUs changes by `share` (+0.5 = +50%, -0.3 = -30%)."""
    if share == 0 or share <= -1:
        raise ValueError("demand change must be non-zero and above -100%")
    return _event("demand_spike" if share > 0 else "demand_dip", skus, first_week, weeks, share, announced)
