"""Event calendars: the reference calendar (seed 0) and randomized ones (other seeds).

Every event has a window, targets, a magnitude and a shape:
  flat      full effect inside the window
  triangle  ramps up to full effect at the midpoint and back down
  ramp      grows from 0 to full effect across the window (drift), then stops
  step      full effect from week_start to the end of the history
Demand events may be announced ahead (planners then put part of them in the forecast).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.config import DEMAND_EVENTS, GeneratorConfig, RandomEventSpec

_MAX_PLACEMENT_TRIES = 200
_INTEGER_MAGNITUDE = ("lead_time_requote", "lead_time_drift", "delivery_delay")
_LABELS = {"demand_spike": "demand spike", "tender_pulse": "tender execution",
           "demand_dip": "demand dip", "execution_pause": "execution pause"}


@dataclass(frozen=True)
class Event:
    type: str
    week_start: int
    week_end: int
    targets: tuple[str, ...]
    magnitude: float
    shape: str
    description: str
    announced_weeks: int = 0


def calendar_for_seed(cfg: GeneratorConfig, seed: int, rng: np.random.Generator,
                      tl: Timeline) -> tuple[Event, ...]:
    quarters = quarter_weeks(tl)
    reference = seed == cfg.events.reference_seed
    planned = festival_events(cfg) + maintenance_events(cfg, quarters, rng, reference)
    if reference:
        events = [_from_spec(s) for s in cfg.events.reference]
        week = cfg.capacity_expansion.reference_week
    else:
        events = random_events(cfg, rng, quarters, avoid=planned)   # breakdowns fit around plans
        week = int(rng.integers(cfg.capacity_expansion.random_week_range[0],
                                cfg.capacity_expansion.random_week_range[1] + 1))
    events += planned + capacity_events(cfg, week)
    return tuple(sorted(events, key=lambda e: (e.week_start, e.type, e.targets)))


def quarter_weeks(tl: Timeline) -> dict[tuple[int, str], list[int]]:
    """(fiscal year end, 'Qn') -> weeks (>= 1) in that fiscal quarter."""
    pos = tl.fiscal_positions()
    out: dict[tuple[int, str], list[int]] = {}
    for t, fy, q in zip(tl.ts, pos.fy_end, pos.quarter):
        if t >= 1:
            out.setdefault((int(fy), f"Q{int(q)}"), []).append(int(t))
    return out


def festival_events(cfg: GeneratorConfig) -> list[Event]:
    f = cfg.line_outages.festival
    return [Event("line_outage", w, w, tuple(f.lines), f.capacity_loss, "flat",
                  with_announcement(f"{f.label}: {' & '.join(f.lines)} capacity -{f.capacity_loss:.0%}",
                                    f.announced_weeks), f.announced_weeks)
            for w in f.weeks if w <= cfg.run.weeks]


def maintenance_events(cfg: GeneratorConfig, quarters: dict[tuple[int, str], list[int]],
                       rng: np.random.Generator, reference: bool) -> list[Event]:
    """One planned shutdown per line per fiscal year, inside the configured quarter."""
    m = cfg.line_outages.maintenance
    events = []
    for (fy, q), weeks in sorted(quarters.items()):
        if q != m.quarter or len(weeks) < m.duration_weeks:
            continue
        for line in m.lines:
            last_start = len(weeks) - m.duration_weeks
            k = (min(m.reference_week_of_quarter.get(line, 1) - 1, last_start) if reference
                 else int(rng.integers(0, last_start + 1)))
            start = weeks[k]
            desc = f"Planned maintenance: {line} shut {m.duration_weeks} wk (FY{fy % 100:02d})"
            events.append(Event("line_outage", start, start + m.duration_weeks - 1, (line,),
                                m.capacity_loss, "flat", with_announcement(desc, m.announced_weeks),
                                m.announced_weeks))
    return events


def capacity_events(cfg: GeneratorConfig, week: int) -> list[Event]:
    if week > cfg.run.weeks:
        return []
    return [Event("capacity_expansion", week, cfg.run.weeks, (line,), float(cap), "step",
                  f"{line} capacity -> {cap}/wk")
            for line, cap in sorted(cfg.capacity_expansion.new_capacity.items())]


def random_events(cfg: GeneratorConfig, rng: np.random.Generator,
                  quarters: dict[tuple[int, str], list[int]],
                  avoid: list[Event] = ()) -> list[Event]:
    quarter_of = {w: q for (_, q), weeks in quarters.items() for w in weeks}
    placed: list[Event] = []
    for spec in cfg.events.random:
        for _ in range(int(rng.integers(spec.count[0], spec.count[1] + 1))):
            event = _place(spec, cfg.run.weeks, placed + list(avoid), rng, quarter_of)
            if event is not None:
                placed.append(event)
    return placed


def shape_profile(event: Event, ts: np.ndarray) -> np.ndarray:
    """Effect strength 0..1 of `event` for every week in `ts`."""
    inside = (ts >= event.week_start) & (ts <= event.week_end)
    if event.shape == "step":
        return (ts >= event.week_start).astype(float)
    if event.shape == "triangle":
        mid = (event.week_start + event.week_end) / 2
        half = (event.week_end - event.week_start) / 2 + 1
        return np.where(inside, np.clip(1 - np.abs(ts - mid) / half, 0, 1), 0.0)
    if event.shape == "ramp":
        span = max(1, event.week_end - event.week_start)
        return np.where(inside, np.clip((ts - event.week_start + 1) / (span + 1), 0, 1), 0.0)
    return inside.astype(float)


def describe(event_type: str, targets: tuple[str, ...], magnitude: float, shape: str) -> str:
    who = " & ".join(targets)
    if event_type in DEMAND_EVENTS:
        return f"{who} {_LABELS[event_type]} {magnitude:+.0%}"
    if event_type == "supply_short":
        return f"{who} availability -> {magnitude:.0%}"
    if event_type == "unreliable":
        return f"{who} shipments unreliable (OTIF ~{magnitude:.0%})"
    if event_type == "lead_time_requote":
        return f"{who} re-quotes lead time +{int(magnitude)} wk"
    if event_type == "lead_time_drift":
        return f"{who} lead time drifts up to +{int(magnitude)} wk (quote unchanged)"
    if event_type == "delivery_delay":
        return f"{who} deliveries due in the window arrive +{int(magnitude)} wk late"
    if event_type == "line_outage":
        return f"{who} outage: capacity -{magnitude:.0%}"
    if event_type == "freight_surge":
        return f"Freight {magnitude:+.0%}" + (" at peak" if shape == "triangle" else "")
    if event_type == "fuel_spike":
        return f"Fuel {magnitude:+.0%}"
    if event_type == "commodity":
        kind = {"step": "permanent step", "triangle": "peak"}.get(shape, "temporary")
        return f"{who.capitalize()} price {magnitude:+.0%} ({kind})"
    return f"{who} {event_type} {magnitude}"


def with_announcement(description: str, announced_weeks: int) -> str:
    return f"{description} [announced {announced_weeks} wk ahead]" if announced_weeks else description


# --------------------------------------------------------------------------- helpers

def _from_spec(spec) -> Event:
    desc = spec.description or describe(spec.type, spec.targets, spec.magnitude, spec.shape)
    return Event(spec.type, spec.week_start, spec.week_end, tuple(spec.targets),
                 float(spec.magnitude), spec.shape, with_announcement(desc, spec.announced_weeks),
                 spec.announced_weeks)


def _place(spec: RandomEventSpec, weeks: int, placed: list[Event], rng: np.random.Generator,
           quarter_of: dict[int, str]) -> Event | None:
    for _ in range(_MAX_PLACEMENT_TRIES):
        duration = int(rng.integers(spec.duration[0], spec.duration[1] + 1))
        start = int(rng.integers(1, max(2, weeks - duration + 2)))
        end = weeks if spec.shape == "step" else min(weeks, start + duration - 1)
        targets = tuple(spec.targets[int(rng.integers(len(spec.targets)))])
        magnitude = float(rng.uniform(*spec.magnitude))
        magnitude = float(round(magnitude)) if spec.type in _INTEGER_MAGNITUDE else round(magnitude, 2)
        announced = (int(rng.integers(spec.announce_lead[0], spec.announce_lead[1] + 1))
                     if rng.random() < spec.announce_probability else 0)
        if spec.quarters is not None and quarter_of.get(start) not in spec.quarters:
            continue
        desc = describe(spec.type, targets, magnitude, spec.shape)
        desc = with_announcement(f"{spec.label}: {desc}" if spec.label else desc, announced)
        candidate = Event(spec.type, start, end, targets, magnitude, spec.shape, desc, announced)
        if not any(_clashes(candidate, other) for other in placed):
            return candidate
    return None


def _clashes(a: Event, b: Event, gap: int = 2) -> bool:
    """Same type, shared target and overlapping windows (with a small gap)."""
    if a.type != b.type or not set(a.targets) & set(b.targets):
        return False
    return a.week_start <= b.week_end + gap and b.week_start <= a.week_end + gap
