"""Turn Shakti Pumps' public revenue figures into demand shapes.

Two outputs per synthetic SKU:
  * yearly levels — log-linear trend fitted to the segment's annual revenue,
    with growth clamped into the configured band, plus a damped share of each
    year's deviation from the trend (keeps the swings, tames the extremes);
  * quarterly seasonal factors (for SKUs that use them) — Q1..Q3 shape from
    complete years, Q4 uplift as the median Q4 / mean(Q1..Q3) ratio over all
    usable years. Excluded years (e.g. FY23 order refusal) are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml


class CalibrationError(ValueError):
    """Raised when the calibration file is incomplete or inconsistent."""


@dataclass(frozen=True)
class SegmentLevels:
    fiscal_years: tuple[str, ...]
    log_levels: tuple[float, ...]    # relative to the first year (first = 0.0)
    raw_growth: float                # fitted annual growth before clamping
    used_growth: float               # growth after clamping into the band


@dataclass(frozen=True)
class Calibration:
    levels: Mapping[str, SegmentLevels]        # sku -> yearly levels
    quarterly_factors: tuple[float, ...]       # Q1..Q4, mean 1
    agri_monthly_factors: tuple[float, ...]    # Apr..Mar, mean 1
    first_fiscal_year_end: int                 # e.g. 2022 for FY22


def load_calibration(path: str | Path, growth_bounds: tuple[float, float],
                     damping: float) -> Calibration:
    path = Path(path)
    if not path.exists():
        raise CalibrationError(f"Calibration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    window = tuple(raw["window"])
    levels = {sku: damped_levels(segment_series(raw, segs, window), window, growth_bounds, damping)
              for sku, segs in raw["segment_map"].items()}
    agri = np.asarray(raw["agri_monthly_factors"], dtype=float)
    if agri.size != 12:
        raise CalibrationError("agri_monthly_factors needs 12 values (Apr..Mar)")
    return Calibration(
        levels=levels,
        quarterly_factors=quarterly_factors(raw["quarterly_total"], set(raw["seasonality_exclude"])),
        agri_monthly_factors=tuple(agri / agri.mean()),
        first_fiscal_year_end=fiscal_year_end(window[0]),
    )


def fiscal_year_end(label: str) -> int:
    """'FY22' -> 2022."""
    if not (label.startswith("FY") and label[2:].isdigit()):
        raise CalibrationError(f"Bad fiscal year label {label!r}")
    return 2000 + int(label[2:])


def segment_series(raw: Mapping, segments: list[str], window: tuple[str, ...]) -> np.ndarray:
    annual = raw["annual_by_customer"]
    missing = [fy for fy in window if fy not in annual]
    if missing:
        raise CalibrationError(f"annual_by_customer lacks {missing}")
    values = np.array([sum(annual[fy][s] for s in segments) for fy in window], dtype=float)
    if (values <= 0).any():
        raise CalibrationError(f"segment {segments} has non-positive revenue")
    return values


def damped_levels(values: np.ndarray, window: tuple[str, ...],
                  growth_bounds: tuple[float, float], damping: float) -> SegmentLevels:
    t = np.arange(len(values), dtype=float)
    logv = np.log(values)
    slope, intercept = np.polyfit(t, logv, 1)
    resid = logv - (intercept + slope * t)
    raw_growth = float(np.exp(slope) - 1)
    used_growth = float(np.clip(raw_growth, *growth_bounds))
    log_levels = np.log1p(used_growth) * t + damping * resid
    log_levels = log_levels - log_levels[0]
    return SegmentLevels(window, tuple(float(x) for x in log_levels), raw_growth, used_growth)


def quarterly_factors(quarterly: Mapping[str, Mapping[str, float]],
                      exclude: set[str]) -> tuple[float, ...]:
    shapes, q4_ratios = [], []
    for fy, q in quarterly.items():
        if fy in exclude:
            continue
        if all(k in q for k in ("Q1", "Q2", "Q3", "Q4")):
            base = np.mean([q["Q1"], q["Q2"], q["Q3"]])
            shapes.append([q["Q1"] / base, q["Q2"] / base, q["Q3"] / base])
            q4_ratios.append(q["Q4"] / base)
        elif "Q4" in q and "annual" in q:
            q4_ratios.append(q["Q4"] / ((q["annual"] - q["Q4"]) / 3))
    if not q4_ratios:
        raise CalibrationError("no usable quarterly data for seasonality")
    shape = np.mean(shapes, axis=0) if shapes else np.ones(3)
    factors = np.append(shape, np.median(q4_ratios))
    return tuple(float(f) for f in factors / factors.mean())
