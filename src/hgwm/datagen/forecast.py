"""Planners' forecasts, made from HISTORY only, at every lag 1..H.

At the end of week i the planners have seen demand up to week i. Their
statistical forecast is Holt smoothing (level + trend) of deseasonalised demand,
times the known seasonal profile:

    stat(i, h) = (L_i + h * b_i) * season[i + h]

and the published forecast adds judgement:

    f(i, h) = stat * bias * exp(judgement[i+h] + lag_noise(i, h)) * optimism * announced

* judgement: AR(1) error per target week — misses persist from week to week;
* lag_noise: grows with sqrt(h - 1) — forecasts made further ahead are worse;
* optimism: during a B execution pause (once it has started) planners keep
  forecasting most of the pre-pause volume;
* announced: events announced ahead enter the forecast (at a share of their size)
  for snapshots made after the announcement;
* bias drift (data v3.1, optional): x exp(b_i) for every snapshot made at the end of week i,
  b an AR(1) per pump - planners go through optimistic and pessimistic phases.

`tx_demand.forecast` for week j is f(j - 1, 1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.config import GeneratorConfig
from hgwm.datagen.events import Event, shape_profile

_ANNOUNCEABLE = ("demand_spike", "tender_pulse")
_OPTIMISM = ("execution_pause",)


@dataclass(frozen=True)
class Forecasts:
    snapshots: Mapping[str, np.ndarray]   # sku -> [n, H] int: made at end of week i for week i+h
    lag1: Mapping[str, np.ndarray]        # sku -> [n] int: forecast for week j made at end of j-1
    horizon: int

    def ahead(self, sku: str, made_i: int, target_i: int) -> float:
        """Forecast for timeline index `target_i` as known at the end of index `made_i`."""
        h = target_i - made_i
        if made_i < 0 or h < 1:
            return float(self.lag1[sku][max(0, target_i)])
        h = min(h, self.horizon)
        return float(self.snapshots[sku][made_i, h - 1])


def make_forecasts(cfg: GeneratorConfig, tl: Timeline, events: tuple[Event, ...],
                   base: Mapping[str, np.ndarray], season: Mapping[str, np.ndarray],
                   actual: Mapping[str, np.ndarray], weekly_growth: Mapping[str, float],
                   rng: np.random.Generator, rng_bias: np.random.Generator | None = None) -> Forecasts:
    spec = cfg.demand.forecast
    snaps, lag1 = {}, {}
    drift = {}
    if spec.bias_drift is not None and rng_bias is not None:
        from hgwm.datagen.exogenous import ar1
        drift = {sku: ar1(rng_bias, len(tl.ts), spec.bias_drift.rho, spec.bias_drift.sd)
                 for sku in sorted(cfg.network.finished)}
    for sku in cfg.network.finished:
        adjust = _adjustment_matrix(events, sku, tl.ts, spec.snapshot_lags,
                                    spec.pause_optimism, spec.announce_share, spec.level_alpha)
        if sku in drift:
            adjust = adjust * np.exp(drift[sku] - spec.bias_drift.sd ** 2 / 2)[:, None]
        snaps[sku] = _snapshots(sku, base[sku], season[sku], actual[sku], weekly_growth[sku],
                                adjust, cfg, rng)
        first = np.rint(base[sku][:1] * spec.bias[sku]).astype(np.int64)
        lag1[sku] = np.concatenate([first, snaps[sku][:-1, 0]])
    return Forecasts(snapshots=snaps, lag1=lag1, horizon=spec.snapshot_lags)


def _snapshots(sku: str, base: np.ndarray, season: np.ndarray, actual: np.ndarray, growth: float,
               adjust: np.ndarray, cfg: GeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    spec = cfg.demand.forecast
    n, horizon = len(base), spec.snapshot_lags
    judgement = _ar1(n, spec.judgement_sd, spec.judgement_ar, rng)
    lag_noise = rng.normal(0, 1, (n, horizon)) * spec.lag_sd * np.sqrt(np.arange(horizon))
    level = base[0] / season[0]
    trend = level * growth
    out = np.zeros((n, horizon), dtype=np.int64)
    for i in range(n):
        y = actual[i] / season[i]
        new_level = spec.level_alpha * y + (1 - spec.level_alpha) * (level + trend)
        trend = spec.trend_beta * (new_level - level) + (1 - spec.trend_beta) * trend
        level = new_level
        for h in range(1, horizon + 1):
            j = min(i + h, n - 1)
            stat = max(0.0, level + h * trend) * season[j]
            value = stat * spec.bias[sku] * np.exp(judgement[j] + lag_noise[i, h - 1]) * adjust[i, h - 1]
            out[i, h - 1] = max(0, int(round(value)))
    return out


def _ar1(n: int, sd: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    shocks = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    out = np.zeros(n)
    out[0] = rng.normal(0, sd)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + shocks[i]
    return out - sd ** 2 / 2          # mean-preserving in levels


def _adjustment_matrix(events: tuple[Event, ...], sku: str, ts: np.ndarray, horizon: int,
                       optimism: float, share: float, alpha: float) -> np.ndarray:
    """[n, H] multiplier for snapshot made at index i about target i+h."""
    n = len(ts)
    adj = np.ones((n, horizon))
    rows = np.arange(n)[:, None]
    targets = np.minimum(rows + np.arange(1, horizon + 1)[None, :], n - 1)
    for e in events:
        if sku not in e.targets:
            continue
        prof = shape_profile(e, ts)[targets]
        start_i = int(np.searchsorted(ts, e.week_start))
        if e.type in _OPTIMISM:
            # Offset only the part of the dip the smoothed level has already absorbed,
            # so the forecast keeps ~`optimism` of the pre-pause volume.
            absorbed = 1 - (1 - alpha) ** np.clip(rows - start_i + 1, 0, None)
            adj = adj * (1 + optimism * abs(e.magnitude) * prof * absorbed)
        elif e.type in _ANNOUNCEABLE and e.announced_weeks > 0:
            known = rows >= start_i - e.announced_weeks
            adj = adj * np.where(known, 1 + share * e.magnitude * prof, 1.0)
    return adj
