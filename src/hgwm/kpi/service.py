"""Customer service KPIs for finished goods.

  fill rate          share of demand shipped from stock in its own week (1 - new backlog / demand)
  service level      share of weeks with no new backlog (cycle service level)
  backorder rate     share of demand shipped late (new backlog that was not cancelled)
  lost sales rate    share of demand cancelled (walked away / lapsed)
  lump releases      deferred backlog shipped in one delivery (quarter ends)

Without tx_backlog (old pilot data) new backlog is the weekly backlog increase and
cancellations / lumps are unknown (reported as NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import kpi_weeks, ratio, with_periods
from hgwm.kpi.demand import missed_demand


def service_weekly(ds: PilotDataset) -> pd.DataFrame:
    if ds.has("tx_backlog"):
        b = kpi_weeks(ds.table("tx_backlog"))
        out = b[["week", "sku", "demand", "shipped", "new_backlog", "cancelled", "released_lump",
                 "open_total"]].rename(columns={"open_total": "backlog"}).astype({"demand": float})
    else:
        d = kpi_weeks(ds.table("tx_demand"))[["week", "sku", "actual"]].rename(columns={"actual": "demand"})
        out = (d.merge(missed_demand(ds), on=["week", "sku"], how="left")
                .rename(columns={"missed_demand": "new_backlog"})
                .merge(ds.table("tx_inventory")[["week", "sku", "backlog"]], on=["week", "sku"], how="left"))
        out[["shipped", "cancelled", "released_lump"]] = np.nan
    out["new_backlog"] = out["new_backlog"].fillna(0.0)
    out["shipped_on_time"] = out["demand"] - out["new_backlog"]
    out["stockout_week"] = out["new_backlog"] > 0
    return with_periods(out, ds).sort_values(["week", "sku"]).reset_index(drop=True)


def service_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        cancelled = g["cancelled"].sum(min_count=1)
        return pd.Series({
            "weeks": g["week"].nunique(),
            "demand": g["demand"].sum(),
            "fill_rate": 1 - ratio(g["new_backlog"], g["demand"]),
            "service_level": 1 - g["stockout_week"].mean(),
            "backorder_rate": ratio(g["new_backlog"] - g["cancelled"].fillna(0), g["demand"]),
            "lost_sales_rate": ratio(cancelled, g["demand"]) if pd.notna(cancelled) else np.nan,
            "lump_released": g["released_lump"].sum(min_count=1),
            "avg_backlog": g["backlog"].mean(),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()
