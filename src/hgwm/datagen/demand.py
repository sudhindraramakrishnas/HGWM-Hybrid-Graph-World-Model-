"""Weekly demand: Shakti-shaped level x seasonality x events x noise.

    demand_t = base_weekly x level(t) x season(t) x events(t) x noise_t

`level` and `season` come from the Shakti calibration. Forecasts are made
separately from history only (see forecast.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.calibration import Calibration, CalibrationError
from hgwm.datagen.config import DEMAND_EVENTS, GeneratorConfig
from hgwm.datagen.events import Event, shape_profile
from hgwm.datagen.forecast import Forecasts, make_forecasts


@dataclass(frozen=True)
class DemandSeries:
    base: Mapping[str, np.ndarray]      # expected demand before events and noise
    season: Mapping[str, np.ndarray]    # seasonal profile (known to planners)
    actual: Mapping[str, np.ndarray]    # realised weekly demand (int)
    forecasts: Forecasts


def seasonal_profiles(cfg: GeneratorConfig, calib: Calibration, tl: Timeline) -> dict[str, np.ndarray]:
    pos = tl.fiscal_positions()
    return {sku: _season(cfg, calib, sku, pos) for sku in cfg.network.finished}


def base_profiles(cfg: GeneratorConfig, calib: Calibration, tl: Timeline) -> dict[str, np.ndarray]:
    """Expected weekly demand per finished SKU before events and noise."""
    fam = {sku: calibration_key(cfg, sku) for sku in cfg.network.finished}
    missing = set(fam.values()) - set(calib.levels)
    if missing:
        raise CalibrationError(f"calibration segment_map has no entry for {sorted(missing)}")
    pos = tl.fiscal_positions()
    x = (pos.fy_end - calib.first_fiscal_year_end) + pos.frac      # years since FY22 start
    season = seasonal_profiles(cfg, calib, tl)
    out = {}
    for sku in cfg.network.finished:
        lv = calib.levels[fam[sku]]
        level = _level_curve(x, lv.log_levels, lv.used_growth)
        out[sku] = cfg.demand.base_weekly[sku] * level * season[sku]
    return out


def event_multipliers(events: tuple[Event, ...], skus: tuple[str, ...],
                      ts: np.ndarray) -> dict[str, np.ndarray]:
    mult = {s: np.ones(len(ts)) for s in skus}
    for e in events:
        if e.type not in DEMAND_EVENTS:
            continue
        prof = shape_profile(e, ts)
        for s in e.targets:
            mult[s] = mult[s] * (1 + e.magnitude * prof)
    return mult


def realise(base: np.ndarray, mult: np.ndarray, cv: float, rng: np.random.Generator,
            bias: np.ndarray | None = None) -> np.ndarray:
    """Integer demand with mean-preserving lognormal noise (x exp(bias) when a persistent log-bias
    with zero mean is given; its variance is then taken out of the noise)."""
    sd = cv
    if bias is not None:
        sd = float(np.sqrt(max(cv ** 2 - bias.var(), 0.0))) if bias.size else cv
    noise = rng.lognormal(-sd ** 2 / 2, sd, size=base.shape)
    if bias is not None:
        noise = noise * np.exp(bias - bias.var() / 2)
    return np.maximum(0, np.rint(base * mult * noise)).astype(np.int64)


def persistent_bias(cfg: GeneratorConfig, n: int, rng: np.random.Generator | None) -> dict[str, np.ndarray]:
    """Data v3.1 (H2): per pump a zero-mean AR(1) log-bias carrying `share` of the noise variance."""
    spec = cfg.demand.persistence
    if spec is None or rng is None:
        return {}
    from hgwm.datagen.exogenous import ar1
    return {sku: ar1(rng, n, spec.rho, cfg.demand.noise_cv[sku] * np.sqrt(spec.share))
            for sku in sorted(cfg.network.finished)}


def demand_and_forecast(cfg: GeneratorConfig, calib: Calibration, tl: Timeline,
                        events: tuple[Event, ...], rng_demand: np.random.Generator,
                        rng_forecast: np.random.Generator,
                        rng_persistence: np.random.Generator | None = None,
                        rng_forecast_bias: np.random.Generator | None = None) -> DemandSeries:
    base = base_profiles(cfg, calib, tl)
    season = seasonal_profiles(cfg, calib, tl)
    mult = event_multipliers(events, cfg.network.finished, tl.ts)
    bias = persistent_bias(cfg, len(tl.ts), rng_persistence)
    actual = {sku: realise(base[sku], mult[sku], cfg.demand.noise_cv[sku], rng_demand, bias.get(sku))
              for sku in cfg.network.finished}
    growth = {sku: (1 + calib.levels[calibration_key(cfg, sku)].used_growth) ** (1 / 52) - 1
              for sku in cfg.network.finished}
    forecasts = make_forecasts(cfg, tl, events, base, season, actual, growth, rng_forecast, rng_forecast_bias)
    return DemandSeries(base=base, season=season, actual=actual, forecasts=forecasts)


# --------------------------------------------------------------------------- helpers

def calibration_key(cfg: GeneratorConfig, sku: str) -> str:
    """The Shakti segment curve a finished SKU follows (its family, or itself)."""
    return cfg.demand.calibration_family.get(sku, sku)


def _level_curve(x: np.ndarray, log_levels: tuple[float, ...], growth: float) -> np.ndarray:
    """Log-linear interpolation between fiscal-year midpoints; trend beyond the ends."""
    knots = np.arange(len(log_levels)) + 0.5
    vals = np.asarray(log_levels)
    slope = np.log1p(growth)
    inner = np.interp(x, knots, vals)
    before = vals[0] + slope * (x - knots[0])
    after = vals[-1] + slope * (x - knots[-1])
    return np.exp(np.where(x < knots[0], before, np.where(x > knots[-1], after, inner)))


def _season(cfg: GeneratorConfig, calib: Calibration, sku: str, pos) -> np.ndarray:
    spec = cfg.demand.seasonality[sku]
    if spec.source == "quarterly":
        raw = np.asarray(calib.quarterly_factors)[pos.quarter - 1]
    elif spec.source == "agri_monthly":
        raw = np.asarray(calib.agri_monthly_factors)[pos.month_offset]
    else:
        return np.ones(len(pos.quarter))
    smoothed = _moving_average(raw, cfg.demand.smoothing_weeks)
    return 1 + spec.weight * (smoothed - 1)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[: len(values)]
