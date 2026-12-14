"""Simulation timeline: week numbers, dates and Indian fiscal positions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np


@dataclass(frozen=True)
class Timeline:
    """Weeks 1-burn_in .. weeks; only weeks >= 1 are written out."""

    weeks: int
    burn_in: int
    start_date: date

    @property
    def ts(self) -> np.ndarray:
        return np.arange(1 - self.burn_in, self.weeks + 1)

    def index(self, t: int) -> int:
        return t + self.burn_in - 1

    def week_start(self, t: int) -> date:
        return self.start_date + timedelta(weeks=int(t) - 1)

    def fiscal_positions(self) -> "FiscalPositions":
        """Fiscal-year index, fraction of year, quarter and month for every week."""
        mids = [self.week_start(t) + timedelta(days=3) for t in self.ts]
        fy_end = np.array([d.year + 1 if d.month >= 4 else d.year for d in mids])
        fy_start = [date(int(y) - 1, 4, 1) for y in fy_end]
        frac = np.array([(m - s).days / 365.25 for m, s in zip(mids, fy_start)])
        month_offset = np.array([(d.month - 4) % 12 for d in mids])
        return FiscalPositions(fy_end=fy_end, frac=frac, quarter=month_offset // 3 + 1,
                               month_offset=month_offset)


@dataclass(frozen=True)
class FiscalPositions:
    fy_end: np.ndarray        # fiscal year end, e.g. 2022 for FY22
    frac: np.ndarray          # 0..1 position within the fiscal year
    quarter: np.ndarray       # 1..4 (Q1 = Apr-Jun)
    month_offset: np.ndarray  # 0..11 (0 = April)


def calendar_rows(tl: Timeline) -> list[tuple]:
    """(week, week_start_date, fiscal_year, fiscal_quarter, month) for weeks >= 1."""
    pos = tl.fiscal_positions()
    rows = []
    for i, t in enumerate(tl.ts):
        if t < 1:
            continue
        rows.append((int(t), tl.week_start(t).isoformat(), f"FY{pos.fy_end[i] % 100:02d}",
                     f"Q{pos.quarter[i]}", int((pos.month_offset[i] + 3) % 12 + 1)))
    return rows
