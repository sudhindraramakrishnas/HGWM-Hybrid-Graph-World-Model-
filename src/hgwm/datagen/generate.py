"""Generate one seed: config + calibration -> events -> demand/forecasts -> simulation -> tables."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.calibration import Calibration
from hgwm.datagen.config import GeneratorConfig
from hgwm.datagen.demand import demand_and_forecast
from hgwm.datagen.events import Event, calendar_for_seed
from hgwm.datagen.exogenous import build_exogenous, misc_supplier_lead_times
from hgwm.datagen.simulate import make_context, run
from hgwm.datagen.writers import build_tables

GENERATOR_VERSION = "3.1.0"     # 2.1: POR + monthly S&OP; 2.2: tx_safety_stock; 3.0: multi-part
                                # suppliers, hidden sub-suppliers, event groups, joint rationing;
                                # 3.1: patterns that build up (reliability drift, persistent demand
                                # bias, forecast-bias drift, customer memory, line wear), all optional
# Order matters: new streams are appended so existing ones keep their numbers.
_STREAMS = ("events", "demand", "forecast", "prices", "operations", "purchasing", "network", "customers", "sop",
            "subtier", "subsuppliers", "supplier_drift", "demand_persistence",
            "forecast_bias")


@dataclass(frozen=True)
class SeedOutput:
    seed: int
    tables: Mapping[str, pd.DataFrame]
    events: tuple[Event, ...]
    manifest: Mapping[str, object]


def rng_streams(seed: int) -> dict[str, np.random.Generator]:
    """Independent, named random streams for one seed (stable across code changes)."""
    children = np.random.SeedSequence(seed).spawn(len(_STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(_STREAMS, children)}


def generate_seed(cfg: GeneratorConfig, calib: Calibration, seed: int, trace=None,
                  extra_events: tuple[Event, ...] = ()) -> SeedOutput:
    """`trace` (diagnostics only) receives the generator's hidden values; output is unchanged.

    `extra_events` (what-if scenarios, Phase 6F.7) are added to the seed's own calendar. Every
    random number is drawn up front in fixed-size arrays, so the run is the same as without them
    until the first week an extra event (or its announcement) touches."""
    rngs = rng_streams(seed)
    tl = Timeline(weeks=cfg.run.weeks, burn_in=cfg.run.burn_in_weeks, start_date=cfg.run.start_date)
    events = calendar_for_seed(cfg, seed, rngs["events"], tl)
    if extra_events:
        events = tuple(sorted(events + tuple(extra_events), key=lambda e: (e.week_start, e.type, e.targets)))
    demand = demand_and_forecast(cfg, calib, tl, events, rngs["demand"], rngs["forecast"],
                                 rngs["demand_persistence"], rngs["forecast_bias"])
    misc_lt = misc_supplier_lead_times(cfg, rngs["network"])
    exo = build_exogenous(cfg, tl, events, demand, misc_lt, rngs)
    result = run(make_context(cfg, tl, exo, trace))
    tables = build_tables(cfg, tl, exo, events, result, misc_lt)
    manifest = _manifest(cfg, calib, seed, events, tables)
    if extra_events:
        manifest["extra_events"] = [e.description for e in extra_events]
    return SeedOutput(seed=seed, tables=tables, events=events, manifest=manifest)


def _manifest(cfg: GeneratorConfig, calib: Calibration, seed: int, events: tuple[Event, ...],
              tables: Mapping[str, pd.DataFrame]) -> dict:
    return {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "calendar": "reference" if seed == cfg.events.reference_seed else "randomized",
        "weeks": cfg.run.weeks,
        "burn_in_weeks": cfg.run.burn_in_weeks,
        "start_date": cfg.run.start_date.isoformat(),
        "n_events": len(events),
        "forecast_target_accuracy": cfg.demand.forecast.target_accuracy,
        "calibration": {
            sku: {"raw_growth": round(lv.raw_growth, 4), "used_growth": round(lv.used_growth, 4),
                  "yearly_levels": [round(float(np.exp(x)), 4) for x in lv.log_levels],
                  "fiscal_years": list(lv.fiscal_years)}
            for sku, lv in calib.levels.items()},
        "quarterly_factors_B": [round(f, 4) for f in calib.quarterly_factors],
        "row_counts": {name: len(df) for name, df in tables.items()},
    }
