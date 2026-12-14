"""Export for the viewer's "Week view" tab: plans made in a week, the position at its end, and KPIs.

Everything comes from the recorded tables and the Phase 2 KPI layer (hgwm.kpi); the
S&OP consensus in force is the pumps' requirement in the supply plan (`por.req`, already exported). The
page only selects a week and sums the weekly components it needs (this week, trailing 13).

    wk = {
      "firm":     {sku: matrix of firm receipts}                              all items
      "lineplan": {line: {"load", "cap", "unmet"}: matrices}                  supply plan by line
      "porders":  [[start, sku, line, plan, good, planned_done, actual_done]] production orders
      "ss":       {sku: {"sigma", "prot", "base", "boost", "review"}: weekly}  how SS was set
      "k":        weekly KPI components per item / supplier / line, and plan accuracy
    }
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.report import compute_kpis

ACCURACY_LAGS = (1, 4)
PLAN_MEASURES = ("demand_forecast", "consensus_plan", "part_requirement", "production", "receipts")
SS_FIELDS = {"sigma": "sigma", "protection_weeks": "prot", "base": "base", "boost": "boost", "review_week": "review"}
SKU_KPIS = {   # short name -> (weekly family, column)
    "missed": ("service", "new_backlog"), "on_time": ("service", "shipped_on_time"),
    "value": ("inventory", "value"), "below": ("inventory", "below_safety_stock"),
    "stockout": ("inventory", "stockout"), "excess_value": ("inventory", "excess_value"),
    "backlog_age": ("inventory", "backlog_oldest_wk"),
    "p_plan": ("production", "plan"), "p_good": ("production", "good"),
    "p_started": ("production", "started"), "p_scrap": ("production", "scrap"),
}
SUPPLIER_KPIS = {"recv": "orders_received", "on_time": "on_time", "in_full": "in_full", "otif": "otif",
                 "delay": "delay_vs_quote_sum", "open_value": "open_po_value", "expedites": "expedites",
                 "exp_cost": "expedite_cost"}
LINE_KPIS = {"util": "utilization_available", "bottleneck": "bottleneck", "outage": "outage",
             "overtime": "overtime", "plan": "plan", "good": "good"}


def week_view(ds: PilotDataset, weeks: list[int], horizon: int) -> dict[str, Any] | None:
    """The Week view export, or None for data without a supply plan of record."""
    if not ds.has("tx_supply_plan"):
        return None
    return {
        "firm": _per_sku(ds.table("tx_supply_plan"), "firm_receipts", weeks, horizon),
        "lineplan": _line_plan(ds, weeks, horizon),
        "porders": _production_orders(ds),
        "ss": _safety_stock_basis(ds, weeks),
        "k": _kpis(ds, weeks),
    }


# --------------------------------------------------------------------------- plans

def matrix(df: pd.DataFrame, value_col: str, weeks: list[int], horizon: int) -> list[list]:
    """Rows = week made (aligned to `weeks`), columns = lag 1..horizon; None where nothing was planned."""
    wide = df.pivot_table(index="week_made", columns="lag", values=value_col, aggfunc="sum")
    wide = wide.reindex(index=weeks, columns=range(1, horizon + 1))
    return [[None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v), 1)) for v in row]
            for row in wide.to_numpy()]


def _per_sku(df: pd.DataFrame, col: str, weeks: list[int], horizon: int) -> dict[str, list]:
    return {sku: matrix(g, col, weeks, horizon) for sku, g in df.groupby("sku")}


def _line_plan(ds: PilotDataset, weeks: list[int], horizon: int) -> dict[str, dict]:
    if not ds.has("tx_supply_plan_lines"):
        return {}
    lp = ds.table("tx_supply_plan_lines")
    return {line: {"load": matrix(g, "planned_load", weeks, horizon), "cap": matrix(g, "planned_capacity", weeks, horizon),
                   "unmet": matrix(g, "unmet_load", weeks, horizon)} for line, g in lp.groupby("line")}


def _production_orders(ds: PilotDataset) -> list[list]:
    if not ds.has("tx_production_orders"):
        return []
    return [[int(o.start_week), o.sku, o.line, int(o.plan), int(o.qty_good), int(o.planned_completion_week),
             int(o.actual_completion_week)] for o in ds.table("tx_production_orders").itertuples(index=False)]


# --------------------------------------------------------------------------- safety stock

def _safety_stock_basis(ds: PilotDataset, weeks: list[int]) -> dict[str, dict] | None:
    if not ds.has("tx_safety_stock"):
        return None
    ss = ds.table("tx_safety_stock")
    out = {}
    for sku, g in ss.groupby("sku"):
        g = g.set_index("week").reindex(weeks)
        out[sku] = {short: _clean(g[col]) for col, short in SS_FIELDS.items()}
    return out


# --------------------------------------------------------------------------- KPIs

def _kpis(ds: PilotDataset, weeks: list[int]) -> dict[str, Any]:
    w = compute_kpis(ds).weekly
    skus = list(ds.table("mdm_skus")["sku"])
    sku = {s: {} for s in skus}
    for short, (family, col) in SKU_KPIS.items():
        for s, vals in _wide(w[family], "sku", col, weeks).items():
            if s in sku:
                sku[s][short] = vals
    sup = {}
    for short, col in SUPPLIER_KPIS.items():
        for s, vals in _wide(w["supplier"], "supplier", col, weeks).items():
            sup.setdefault(s, {})[short] = vals
    line = {}
    for short, col in LINE_KPIS.items():
        for s, vals in _wide(w["line"], "line", col, weeks).items():
            line.setdefault(s, {})[short] = vals
    bought = set(ds.table("mdm_skus").query("make_or_buy == 'buy'")["sku"])
    return {"sku": sku, "sup": sup, "line": line, "plan": _plan_accuracy(w.get("plans"), weeks, bought)}


def _wide(df: pd.DataFrame, key: str, col: str, weeks: list[int]) -> dict[str, list]:
    wide = df.pivot_table(index="week", columns=key, values=col, aggfunc="sum").reindex(weeks).fillna(0.0)
    return {str(k): _clean(wide[k], 3) for k in wide.columns}


def _plan_accuracy(plans: pd.DataFrame | None, weeks: list[int], bought: set[str]) -> dict[str, dict]:
    """Per measure and lag, weekly sums over items: |planned - actual|, actual, planned (None = no plan).

    "receipts" is split into receipts_bought (supplier deliveries) and receipts_made (factory output).
    """
    if plans is None or plans.empty:
        return {}
    out: dict[str, dict] = {}
    p = plans[plans["lag"].isin(ACCURACY_LAGS) & plans["measure"].isin(PLAN_MEASURES)]
    p = p.assign(err=(p["planned"] - p["actual"]).abs())
    is_rec = p["measure"] == "receipts"
    p.loc[is_rec, "measure"] = np.where(p.loc[is_rec, "sku"].isin(bought), "receipts_bought", "receipts_made")
    for (measure, lag), g in p.groupby(["measure", "lag"]):
        s = g.groupby("week")[["err", "actual", "planned"]].sum().reindex(weeks)
        out.setdefault(measure, {})[str(int(lag))] = {c: _clean(s[c], 1, keep_nan=True) for c in ("err", "actual", "planned")}
    return out


def _clean(s: pd.Series | np.ndarray, digits: int = 2, keep_nan: bool = False) -> list:
    arr = np.round(np.asarray(pd.to_numeric(pd.Series(s), errors="coerce"), dtype=float), digits)
    return [None if np.isnan(v) and keep_nan else (0 if np.isnan(v) else (int(v) if float(v).is_integer() else float(v)))
            for v in arr]
