"""Week -> fiscal period, from calendar.csv when present (else 52-week years, 13-week quarters)."""
from __future__ import annotations

from typing import Iterable

import pandas as pd

from hgwm.data.loader import PilotDataset

WEEKS_PER_YEAR, WEEKS_PER_QUARTER = 52, 13


def week_periods(ds: PilotDataset, weeks: Iterable[int] | None = None) -> pd.DataFrame:
    """Columns: week, week_start_date, fiscal_year, fiscal_quarter, week_of_year."""
    weeks = list(ds.weeks if weeks is None else weeks)
    out = pd.DataFrame({"week": weeks})
    if ds.has("calendar"):
        cal = ds.table("calendar")[["week", "week_start_date", "fiscal_year", "fiscal_quarter"]]
        out = out.merge(cal, on="week", how="left")
        if out["fiscal_year"].isna().any():
            raise ValueError("calendar.csv does not cover every requested week")
    else:
        out["week_start_date"] = ""
        out["fiscal_year"] = [f"Y{(w - 1) // WEEKS_PER_YEAR + 1}" for w in weeks]
        out["fiscal_quarter"] = [f"Q{(w - 1) % WEEKS_PER_YEAR // WEEKS_PER_QUARTER + 1}" for w in weeks]
    out["week_of_year"] = [(w - 1) % WEEKS_PER_YEAR + 1 for w in weeks]
    return out
