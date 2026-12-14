"""Demand KPIs: forecast accuracy (1 - WMAPE), bias (sum forecast / sum actual), missed demand."""
from __future__ import annotations

import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import kpi_weeks, ratio, with_periods


def demand_weekly(ds: PilotDataset) -> pd.DataFrame:
    d = kpi_weeks(ds.table("tx_demand"))
    d["abs_error"] = (d["forecast"] - d["actual"]).abs()
    d = d.merge(missed_demand(ds), on=["week", "sku"], how="left")
    d["missed_demand"] = d["missed_demand"].fillna(0.0)
    return with_periods(d, ds).sort_values(["week", "sku"]).reset_index(drop=True)


def missed_demand(ds: PilotDataset) -> pd.DataFrame:
    """Demand not shipped in its own week: tx_backlog.new_backlog, else the backlog increase."""
    if ds.has("tx_backlog"):
        b = ds.table("tx_backlog")
        return b[["week", "sku"]].assign(missed_demand=b["new_backlog"].astype(float))
    inv = ds.table("tx_inventory").sort_values(["sku", "week"])
    rise = inv.groupby("sku")["backlog"].diff().fillna(inv["backlog"]).clip(lower=0)
    return inv[["week", "sku"]].assign(missed_demand=rise.astype(float))


def demand_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "weeks": g["week"].nunique(),
            "demand": g["actual"].sum(),
            "forecast_accuracy": 1 - ratio(g["abs_error"], g["actual"]),
            "forecast_bias": ratio(g["forecast"], g["actual"]),
            "missed_demand": g["missed_demand"].sum(),
            "missed_demand_share": ratio(g["missed_demand"], g["actual"]),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()
