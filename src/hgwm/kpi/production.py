"""Production KPIs: plan attainment, plan-vs-actual gap, yield and scrap, utilization, bottlenecks.

Per made SKU: plan (frozen plan for the week), started (units put into work —
from tx_allocation when present, else good / yield) and good output.
Per line: utilization against nominal (installed) and against available capacity
(after stoppages); a bottleneck week has available utilization >= the threshold.
"""
from __future__ import annotations

import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import KpiSettings, kpi_weeks, ratio, safe_div, with_periods


def production_weekly(ds: PilotDataset) -> pd.DataFrame:
    p = kpi_weeks(ds.table("tx_production"))[["week", "sku", "line", "plan", "actual", "yield"]]
    p = p.rename(columns={"actual": "good"})
    if ds.has("tx_allocation"):
        a = ds.table("tx_allocation")[["week", "line", "sku", "allocated", "started"]]
        p = p.merge(a, on=["week", "line", "sku"], how="left")
    else:
        p["allocated"] = p["plan"]
        p["started"] = safe_div(p["good"], p["yield"]).round().fillna(p["good"])
    p["attainment"] = safe_div(p["good"], p["plan"])
    p["plan_gap"] = p["plan"] - p["good"]
    p["scrap"] = (p["started"] - p["good"]).clip(lower=0)
    return with_periods(p, ds).sort_values(["week", "line", "sku"]).reset_index(drop=True)


def line_weekly(ds: PilotDataset, settings: KpiSettings = KpiSettings()) -> pd.DataFrame:
    cap = kpi_weeks(ds.table("tx_capacity"))
    if "available_capacity" not in cap.columns:
        cap = cap.assign(available_capacity=cap["nominal_capacity"])
    if "overtime_capacity" not in cap.columns:
        cap = cap.assign(overtime_capacity=0)
    prod = (kpi_weeks(ds.table("tx_production")).groupby(["week", "line"])[["plan", "actual"]].sum()
            .rename(columns={"actual": "good"}).reset_index())
    out = cap.merge(prod, on=["week", "line"], how="left").fillna({"plan": 0.0, "good": 0.0})
    out["utilization_nominal"] = safe_div(out["used"], out["nominal_capacity"])
    out["utilization_available"] = safe_div(out["used"], out["available_capacity"]).fillna(1.0)
    out["bottleneck"] = out["utilization_available"] >= settings.bottleneck_utilization
    out["outage"] = out["available_capacity"] - out["overtime_capacity"] < out["nominal_capacity"]
    out["overtime"] = out["overtime_capacity"] > 0
    out["plan_gap"] = out["plan"] - out["good"]
    return with_periods(out, ds).sort_values(["week", "line"]).reset_index(drop=True)


def production_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "weeks": g["week"].nunique(),
            "plan": g["plan"].sum(), "good": g["good"].sum(),
            "plan_attainment": ratio(g["good"], g["plan"]),
            "plan_gap": g["plan_gap"].sum(),
            "yield": ratio(g["good"], g["started"]),
            "scrap": g["scrap"].sum(),
            "scrap_rate": ratio(g["scrap"], g["started"]),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()


def line_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "weeks": g["week"].nunique(),
            "utilization_nominal": ratio(g["used"], g["nominal_capacity"]),
            "utilization_available": ratio(g["used"], g["available_capacity"]),
            "peak_utilization": g["utilization_available"].max(),
            "bottleneck_weeks": int(g["bottleneck"].sum()),
            "outage_weeks": int(g["outage"].sum()),
            "overtime_weeks": int(g["overtime"].sum()),
            "plan_attainment": ratio(g["good"], g["plan"]),
            "plan_gap": g["plan_gap"].sum(),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()
