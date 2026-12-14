"""Everything the world does regardless of decisions, pre-drawn per seed.

All random numbers the simulation needs are drawn up front from separate
streams, so changing one part of the model never reshuffles another part.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.config import GeneratorConfig, PriceSeries
from hgwm.datagen.demand import DemandSeries
from hgwm.datagen.events import Event, shape_profile
from hgwm.datagen.forecast import Forecasts


@dataclass(frozen=True)
class PoDraws:
    miss_u: np.ndarray       # < miss probability -> this week's order misses OTIF
    kind_u: np.ndarray       # picks late / short / both
    late_u: np.ndarray       # picks how many weeks late
    short_frac: np.ndarray   # received / ordered for short shipments
    freight_u: np.ndarray    # < freight_delay_prob -> +1 week in a freight surge
    expedite_u: np.ndarray   # < expedite probability -> planner expedites
    early_u: np.ndarray      # < early_prob -> arrives a week before the promise


@dataclass(frozen=True)
class Exogenous:
    base_demand: Mapping[str, np.ndarray]
    demand: Mapping[str, np.ndarray]
    forecasts: Forecasts
    availability: Mapping[str, np.ndarray]      # per supplier, 0..1
    otif: Mapping[str, np.ndarray]              # per supplier, 0..1
    quoted_lt: Mapping[str, np.ndarray]         # per supplier, weeks the supplier promises
    lt_drift: Mapping[str, np.ndarray]          # per supplier, extra weeks not in the quote
    freight_active: np.ndarray                  # bool: a freight surge is on
    prices: Mapping[str, np.ndarray]            # per commodity
    freight_index: np.ndarray
    fuel_index: np.ndarray
    installed_capacity: Mapping[str, np.ndarray]  # per line, units / week (incl. expansions)
    capacity: Mapping[str, np.ndarray]          # per line, AVAILABLE units / week (after outages)
    outages: tuple[Event, ...]                  # line_outage events (planners see announced ones)
    yield_: Mapping[str, np.ndarray]            # per made SKU
    efficiency: Mapping[str, np.ndarray]        # per line, before congestion
    priority: Mapping[str, np.ndarray]          # per made SKU, rationing weight
    stretch_u: Mapping[str, np.ndarray]         # per made SKU, make-lead-time stretch draw
    disposition_u: Mapping[str, np.ndarray]     # per finished SKU, backlog disposition draw
    po: Mapping[str, PoDraws]                   # per bought SKU
    sop_u: np.ndarray                           # [weeks, k] uniform draws for S&OP judgement
    # Phase 6E test C: hidden OTIF ceiling per supplier (sub-supplier episodes); empty = none
    hidden_otif_cut: Mapping[str, np.ndarray] = MappingProxyType({})
    # (start, end, supplier, otif) for the 6E option; (..., sub-supplier name) when subsuppliers are set
    subtier_episodes: tuple[tuple, ...] = ()
    # what-if (Phase 6F.7b): delivery_delay events - deliveries due in the window arrive k weeks late
    delivery_delays: tuple[Event, ...] = ()


SOP_DRAWS = 32      # judgement draws available to one S&OP cycle


def ar1(rng: np.random.Generator, n: int, rho: float, sd: float) -> np.ndarray:
    """A stationary AR(1) series with weekly persistence `rho` and standard deviation `sd`."""
    eps = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = sd * eps[0]
    step = sd * np.sqrt(1 - rho ** 2)
    for k in range(1, n):
        x[k] = rho * x[k - 1] + step * eps[k]
    return x


def supplier_series(cfg: GeneratorConfig, events: tuple[Event, ...], ts: np.ndarray,
                    rng: np.random.Generator | None = None):
    names = cfg.network.supplier_names()
    base_otif = cfg.operations.supplier.otif_baseline
    avail = {s: np.ones(len(ts)) for s in names}
    otif = {s: np.full(len(ts), base_otif) for s in names}
    drift = cfg.operations.supplier.reliability_drift
    if drift is not None and rng is not None:       # data v3.1 (H1): good and bad patches
        logit = np.log(base_otif / (1 - base_otif))
        otif = {s: 1 / (1 + np.exp(-(logit + ar1(rng, len(ts), drift.rho, drift.sd)))) for s in sorted(names)}
    for e in events:
        prof = shape_profile(e, ts)
        for s in e.targets:
            if e.type == "supply_short":
                avail[s] = np.minimum(avail[s], 1 - (1 - e.magnitude) * prof)
            elif e.type == "unreliable":
                otif[s] = np.minimum(otif[s], base_otif - (base_otif - e.magnitude) * prof)
    return avail, otif


def lead_time_series(cfg: GeneratorConfig, events: tuple[Event, ...], ts: np.ndarray,
                     misc_lt: Mapping[str, int]):
    """Quoted lead time (re-quotes) and unquoted drift, in whole weeks, per supplier."""
    nominal = {k: v.nominal_lt_wk for k, v in cfg.network.suppliers.items()} | dict(misc_lt)
    quoted = {s: np.full(len(ts), lt, dtype=np.int64) for s, lt in nominal.items()}
    drift = {s: np.zeros(len(ts), dtype=np.int64) for s in nominal}
    for e in events:
        prof = shape_profile(e, ts)
        for s in e.targets:
            if e.type == "lead_time_requote":
                quoted[s] = np.maximum(quoted[s], nominal[s] + np.rint(e.magnitude * prof).astype(np.int64))
            elif e.type == "lead_time_drift":
                drift[s] = drift[s] + np.rint(e.magnitude * prof).astype(np.int64)
    return quoted, drift


def price_series(cfg: GeneratorConfig, events: tuple[Event, ...], ts: np.ndarray,
                 rng: np.random.Generator):
    p = cfg.prices
    prices = {}
    for name, spec in p.commodities.items():
        mult = np.ones(len(ts))
        for e in events:
            if e.type == "commodity" and name in e.targets:
                mult = mult * (1 + e.magnitude * shape_profile(e, ts))
        prices[name] = np.round(_drifting(spec, ts, rng) * mult, 2)
    freight_mult, fuel_mult = np.ones(len(ts)), np.ones(len(ts))
    active = np.zeros(len(ts), dtype=bool)
    for e in events:
        prof = shape_profile(e, ts)
        if e.type == "freight_surge":
            freight_mult = freight_mult * (1 + e.magnitude * prof)
            active = active | (prof > 0)
        elif e.type == "fuel_spike":
            fuel_mult = fuel_mult * (1 + e.magnitude * prof)
            freight_mult = freight_mult * (1 + p.fuel_freight_passthrough * e.magnitude * prof)
    freight = np.round(_drifting(p.freight, ts, rng) * freight_mult, 1)
    fuel = np.round(_drifting(p.fuel, ts, rng) * fuel_mult, 1)
    return prices, freight, fuel, active


def capacity_series(cfg: GeneratorConfig, events: tuple[Event, ...], ts: np.ndarray):
    """(installed, available) capacity per line: expansions raise installed capacity,
    outages cut what is available (overlapping outages compound)."""
    installed = {line: np.full(len(ts), spec.capacity_per_wk, dtype=np.int64)
                 for line, spec in cfg.network.lines.items()}
    for e in events:
        if e.type == "capacity_expansion":
            for line in e.targets:
                installed[line] = np.where(ts >= e.week_start, int(e.magnitude), installed[line])
    factor = {line: np.ones(len(ts)) for line in installed}
    for e in events:
        if e.type == "line_outage":
            for line in e.targets:
                factor[line] = factor[line] * (1 - e.magnitude * shape_profile(e, ts))
    available = {line: np.floor(installed[line] * np.clip(factor[line], 0, 1)).astype(np.int64)
                 for line in installed}
    return installed, available


def operations_draws(cfg: GeneratorConfig, ts: np.ndarray, rng: np.random.Generator):
    ops = cfg.operations
    n = len(ts)
    yields = {s: np.minimum(1.0, rng.normal(m, sd, n)) for s, (m, sd) in sorted(ops.yield_.items())}
    eff = ops.efficiency
    efficiency = {line: np.clip(rng.normal(eff.mean, eff.sd, n), eff.floor, 1.0)
                  for line in sorted(cfg.network.lines)}
    alloc = ops.allocation
    priority = {s: alloc.priority_mean.get(s, 1.0) * rng.lognormal(0, alloc.priority_log_sd, n)
                for s in sorted(ops.yield_)}
    stretch = {s: rng.random(n) for s in sorted(ops.yield_)}
    return yields, efficiency, priority, stretch


def po_draws(cfg: GeneratorConfig, ts: np.ndarray, rng: np.random.Generator) -> dict[str, PoDraws]:
    lo, hi = cfg.operations.supplier.short_fraction
    n = len(ts)
    return {s: PoDraws(miss_u=rng.random(n), kind_u=rng.random(n), late_u=rng.random(n),
                       short_frac=rng.uniform(lo, hi, n), freight_u=rng.random(n),
                       expedite_u=rng.random(n), early_u=rng.random(n))
            for s in sorted(cfg.network.bought)}


def misc_supplier_lead_times(cfg: GeneratorConfig, rng: np.random.Generator) -> dict[str, int]:
    m = cfg.network.misc_suppliers
    return {f"S{m.first_index + i}": int(rng.choice(m.lead_time_choices)) for i in range(m.count)}


def subtier_series(cfg: GeneratorConfig, ts: np.ndarray, rng: np.random.Generator):
    """Hidden sub-supplier episodes (config `subtier`): per supplier an OTIF ceiling series
    (1 outside episodes) and the episode list. Starts avoid the first 10 and last weeks."""
    st = cfg.subtier
    n_ep = int(rng.integers(st.episodes[0], st.episodes[1] + 1))
    longest = st.duration_weeks[1] + st.lag_weeks[1]
    lo, hi = 10, int(ts.max()) - longest
    starts: list[int] = []
    for _ in range(1000):
        if len(starts) == n_ep:
            break
        s = int(rng.integers(lo, hi + 1))
        if all(abs(s - x) >= longest + st.min_gap_weeks for x in starts):
            starts.append(s)
    cut = {st.first: np.ones(len(ts)), st.then: np.ones(len(ts))}
    episodes = []
    for s in sorted(starts):
        d = int(rng.integers(st.duration_weeks[0], st.duration_weeks[1] + 1))
        lag = int(rng.integers(st.lag_weeks[0], st.lag_weeks[1] + 1))
        level = float(rng.uniform(*st.otif))
        for sup, start in ((st.first, s), (st.then, s + lag)):
            on = (ts >= start) & (ts <= start + d - 1)
            cut[sup] = np.where(on, np.minimum(cut[sup], level), cut[sup])
            episodes.append((start, start + d - 1, sup, round(level, 3)))
    return MappingProxyType(cut), tuple(episodes)


def subsupplier_series(cfg: GeneratorConfig, ts: np.ndarray, rng: np.random.Generator):
    """Hidden sub-suppliers (config `subsuppliers`): OTIF ceilings on every supplier they feed.

    Per sub-supplier: 2-3 episodes; in each, feeds[0] is capped first and every next supplier
    `lag` weeks after the previous one, all for the same duration and level."""
    cut: dict[str, np.ndarray] = {}
    episodes = []
    for sub in cfg.subsuppliers:
        n_ep = int(rng.integers(sub.episodes[0], sub.episodes[1] + 1))
        longest = sub.duration_weeks[1] + sub.lag_weeks[1] * (len(sub.feeds) - 1)
        lo, hi = 10, int(ts.max()) - longest
        starts: list[int] = []
        for _ in range(1000):
            if len(starts) == n_ep:
                break
            s = int(rng.integers(lo, hi + 1))
            if all(abs(s - x) >= longest + sub.min_gap_weeks for x in starts):
                starts.append(s)
        for s in sorted(starts):
            d = int(rng.integers(sub.duration_weeks[0], sub.duration_weeks[1] + 1))
            level = float(rng.uniform(*sub.otif))
            start = s
            for k, sup in enumerate(sub.feeds):
                if k:
                    start += int(rng.integers(sub.lag_weeks[0], sub.lag_weeks[1] + 1))
                on = (ts >= start) & (ts <= start + d - 1)
                cut[sup] = np.where(on, np.minimum(cut.get(sup, np.ones(len(ts))), level),
                                    cut.get(sup, np.ones(len(ts))))
                episodes.append((start, start + d - 1, sup, round(level, 3), sub.name))
    return MappingProxyType(cut), tuple(episodes)


def _merge_cuts(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    out = dict(a)
    for k, v in b.items():
        out[k] = np.minimum(out[k], v) if k in out else v
    return MappingProxyType(out)


def _drifting(spec: PriceSeries, ts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    trend = spec.base * (1 + spec.weekly_drift) ** ts
    return trend * rng.lognormal(-spec.noise_sd ** 2 / 2, spec.noise_sd, len(ts))


def build_exogenous(cfg: GeneratorConfig, tl: Timeline, events: tuple[Event, ...],
                    demand: DemandSeries, misc_lt: Mapping[str, int],
                    rngs: Mapping[str, np.random.Generator]) -> Exogenous:
    ts = tl.ts
    avail, otif = supplier_series(cfg, events, ts, rngs.get("supplier_drift"))
    quoted, drift = lead_time_series(cfg, events, ts, misc_lt)
    prices, freight, fuel, active = price_series(cfg, events, ts, rngs["prices"])
    yields, efficiency, priority, stretch = operations_draws(cfg, ts, rngs["operations"])
    customers = rngs["customers"]
    installed, available = capacity_series(cfg, events, ts)
    cut, episodes = (subtier_series(cfg, ts, rngs["subtier"]) if cfg.subtier.enabled
                     else (MappingProxyType({}), ()))
    if cfg.subsuppliers:
        sub_cut, sub_episodes = subsupplier_series(cfg, ts, rngs["subsuppliers"])
        cut = _merge_cuts(cut, sub_cut)
        episodes = tuple(e + ("subtier",) for e in episodes) + sub_episodes
    return Exogenous(
        base_demand=demand.base, demand=demand.actual, forecasts=demand.forecasts,
        availability=avail, otif=otif, quoted_lt=quoted, lt_drift=drift, freight_active=active,
        prices=prices, freight_index=freight, fuel_index=fuel,
        installed_capacity=installed, capacity=available,
        outages=tuple(e for e in events if e.type == "line_outage"),
        yield_=yields, efficiency=efficiency, priority=priority, stretch_u=stretch,
        disposition_u={s: customers.random(len(ts)) for s in cfg.network.finished},
        po=po_draws(cfg, ts, rngs["purchasing"]),
        sop_u=rngs["sop"].random((len(ts), SOP_DRAWS)),
        hidden_otif_cut=cut, subtier_episodes=episodes,
        delivery_delays=tuple(e for e in events if e.type == "delivery_delay"),
    )
