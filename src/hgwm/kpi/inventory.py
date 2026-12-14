"""Inventory KPIs: value, weeks of cover, turns, below safety stock, stock-outs, excess, backlog age.

Usage per week = units leaving stock (shipped + consumed) from tx_ledger; without a
ledger (old pilot data) it is approximated by demand for finished goods and by the
BOM explosion of planned production for components.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import KpiSettings, backlog_age, kpi_weeks, ratio, safe_div, with_periods


def inventory_weekly(ds: PilotDataset, settings: KpiSettings = KpiSettings()) -> pd.DataFrame:
    inv = kpi_weeks(ds.table("tx_inventory"))[["week", "sku", "on_hand", "backlog"]]
    skus = ds.table("mdm_skus").set_index("sku")
    out = (inv.merge(usage(ds), on=["week", "sku"], how="left")
              .merge(safety_stock(ds), on=["week", "sku"], how="left"))
    out["usage"] = out["usage"].fillna(0.0)
    out = out.sort_values(["sku", "week"]).reset_index(drop=True)
    out["unit_cost"] = out["sku"].map(skus["unit_cost"]).astype(float)
    out["value"] = out["on_hand"] * out["unit_cost"]
    out["usage_avg"] = (out.groupby("sku")["usage"]
                        .transform(lambda s: s.rolling(settings.usage_window_weeks, min_periods=1).mean()))
    out["cover_weeks"] = safe_div(out["on_hand"], out["usage_avg"]).fillna(settings.cover_cap_weeks) \
        .clip(upper=settings.cover_cap_weeks)
    out["below_safety_stock"] = out["on_hand"] < out["safety_stock"]
    out["stockout"] = out["on_hand"] <= 0
    target = settings.excess_factor * (out["safety_stock"] + out["usage_avg"])
    out["excess_qty"] = (out["on_hand"] - target).clip(lower=0)
    out["excess_value"] = out["excess_qty"] * out["unit_cost"]
    out = out.merge(_backlog_ages(ds), on=["week", "sku"], how="left")
    out[["backlog_oldest_wk", "backlog_mean_age_wk"]] = out[["backlog_oldest_wk", "backlog_mean_age_wk"]].fillna(0.0)
    return with_periods(out, ds).sort_values(["week", "sku"]).reset_index(drop=True)


def usage(ds: PilotDataset) -> pd.DataFrame:
    if ds.has("tx_ledger"):
        led = ds.table("tx_ledger")
        return led[["week", "sku"]].assign(usage=(led["shipped"] + led["consumed"]).astype(float))
    demand = ds.table("tx_demand")[["week", "sku", "actual"]].rename(columns={"actual": "usage"})
    plan = ds.table("tx_production")[["week", "sku", "plan"]]
    bom = ds.table("mdm_bom")
    comp = plan.merge(bom, left_on="sku", right_on="parent_sku")
    comp = (comp.assign(usage=comp["plan"] * comp["qty_per"])
            .groupby(["week", "child_sku"])["usage"].sum().rename_axis(["week", "sku"]).reset_index())
    return pd.concat([demand, comp], ignore_index=True).groupby(["week", "sku"], as_index=False)["usage"].sum()


def safety_stock(ds: PilotDataset) -> pd.DataFrame:
    """Time-varying safety stock from the node-week table if present, else master data."""
    if ds.has("gnn_node_week_features"):
        f = ds.table("gnn_node_week_features")
        f = f[f["node_id"].str.startswith("ns_")]
        return pd.DataFrame({"week": f["week"], "sku": f["node_id"].str[3:],
                             "safety_stock": f["safety_stock"].astype(float)})
    policy = ds.table("mdm_inventory_policy")[["sku", "safety_stock"]]
    return pd.DataFrame({"week": ds.weeks}).merge(policy, how="cross")


def _backlog_ages(ds: PilotDataset) -> pd.DataFrame:
    frames = []
    if ds.has("tx_backlog"):
        b = kpi_weeks(ds.table("tx_backlog")).sort_values(["sku", "week"])
        for sku, g in b.groupby("sku"):
            removed = g["shipped_from_backlog"] + g["cancelled"]
            first = g.iloc[0]
            opening = first["open_total"] - first["new_backlog"] + removed.iloc[0]
            oldest, mean = backlog_age(g["week"], opening, g["new_backlog"], removed)
            frames.append(pd.DataFrame({"week": g["week"], "sku": sku,
                                        "backlog_oldest_wk": oldest, "backlog_mean_age_wk": mean}))
    else:
        inv = kpi_weeks(ds.table("tx_inventory")).sort_values(["sku", "week"])
        for sku, g in inv.groupby("sku"):
            delta = g["backlog"].diff().fillna(0.0)
            oldest, mean = backlog_age(g["week"], g["backlog"].iloc[0], delta.clip(lower=0), (-delta).clip(lower=0))
            frames.append(pd.DataFrame({"week": g["week"], "sku": sku,
                                        "backlog_oldest_wk": oldest, "backlog_mean_age_wk": mean}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["week", "sku", "backlog_oldest_wk", "backlog_mean_age_wk"])


def inventory_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        n = g["week"].nunique()
        return pd.Series({
            "weeks": n,
            "avg_on_hand": g["on_hand"].mean(),
            "avg_value": g.groupby("week")["value"].sum().mean(),
            "turns_per_year": ratio(g["usage"] * g["unit_cost"], g["value"]) * 52 if n else np.nan,
            "avg_cover_weeks": g["cover_weeks"].mean(),
            "weeks_below_safety_stock": int(g["below_safety_stock"].sum()),
            "stockout_weeks": int(g["stockout"].sum()),
            "excess_share": g["excess_qty"].gt(0).mean(),
            "avg_excess_value": g.groupby("week")["excess_value"].sum().mean(),
            "avg_backlog": g["backlog"].mean(),
            "max_backlog_age_wk": g["backlog_oldest_wk"].max(),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()
