"""Shared KPI settings and helpers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.data.periods import week_periods


@dataclass(frozen=True)
class KpiSettings:
    excess_factor: float = 1.5          # excess = stock above factor x (safety stock + 1 week of usage)
    usage_window_weeks: int = 4         # trailing window for average weekly usage
    bottleneck_utilization: float = 0.90
    cover_cap_weeks: float = 52.0


def ratio(num, den) -> float:
    """num / den, NaN when den is 0 (scalar or Series sums)."""
    num, den = float(np.sum(num)), float(np.sum(den))
    return num / den if den > 0 else float("nan")


def safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.where(den != 0)


def with_periods(df: pd.DataFrame, ds: PilotDataset) -> pd.DataFrame:
    periods = week_periods(ds)[["week", "fiscal_year", "fiscal_quarter"]]
    return df.merge(periods, on="week", how="left")


def kpi_weeks(df: pd.DataFrame, col: str = "week") -> pd.DataFrame:
    """Drop the opening rows (week <= 0) written for orders open at the start."""
    return df[df[col] >= 1].copy()


def backlog_age(weeks, opening: float, added, removed) -> tuple[np.ndarray, np.ndarray]:
    """FIFO estimate of backlog age at the close of each week.

    Returns (age of the oldest open unit, quantity-weighted mean age) in weeks;
    0 when nothing is open. Lump lots that ship later are treated as FIFO too,
    so this is an estimate, not a lot-level record.
    """
    weeks = list(weeks)
    lots: deque[list[float]] = deque()
    if opening > 0:
        lots.append([weeks[0], float(opening)])
    oldest, mean_age = np.zeros(len(weeks)), np.zeros(len(weeks))
    for i, (t, add, rem) in enumerate(zip(weeks, added, removed)):
        if add > 0:
            lots.append([t, float(add)])
        rem = float(rem)
        while rem > 1e-9 and lots:
            take = min(rem, lots[0][1])
            lots[0][1] -= take
            rem -= take
            if lots[0][1] <= 1e-9:
                lots.popleft()
        qty = sum(q for _, q in lots)
        if qty > 1e-9:
            oldest[i] = t - lots[0][0]
            mean_age[i] = sum((t - w) * q for w, q in lots) / qty
    return oldest, mean_age
