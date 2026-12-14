"""Plan vs actual by lag: DP forecast, S&OP consensus and the supply plan of record (POR).

For a target week w and lag L, "planned" is what the plan made at the end of week
w - L said about week w; "actual" is what week w recorded.

  measure               SKUs       planned (made at w - L)            actual (week w)
  demand_forecast       finished   DP forecast (unconstrained)        customer demand
  consensus_plan        finished   S&OP consensus in force            customer demand
  part_requirement      parts      POR requirement (MRP)              consumption
  production            made       POR planned starts                 units started
  receipts              all        POR planned receipts               receipts + good output
  balance               all        POR projected balance              on hand - backlog

Accuracy = 1 - sum|planned - actual| / sum actual; bias = sum planned / sum actual.
"""
from __future__ import annotations

import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import kpi_weeks, ratio, with_periods

LAGS = (1, 4, 8, 13)
MEASURES = ("demand_forecast", "consensus_plan", "part_requirement", "production", "receipts", "balance")


def plans_weekly(ds: PilotDataset, lags: tuple[int, ...] = LAGS) -> pd.DataFrame:
    """Long table: week, sku, measure, lag, planned, actual (empty without a supply plan)."""
    if not ds.has("tx_supply_plan"):
        return pd.DataFrame(columns=["week", "sku", "measure", "lag", "planned", "actual"])
    actual = _actuals(ds)
    sp = ds.table("tx_supply_plan")
    sp = sp[sp["lag"].isin(lags)].rename(columns={"target_week": "week"})
    finished = set(ds.table("mdm_skus").query("type == 'finished'")["sku"])
    made = set(ds.table("mdm_skus").query("make_or_buy == 'make'")["sku"])
    fc = ds.table("tx_forecast_snapshots").rename(columns={"target_week": "week"})
    fc = fc[fc["lag"].isin(lags)]
    frames = [
        _pair(fc, "forecast", actual, "demand", "demand_forecast"),
        _pair(sp[sp["sku"].isin(finished)], "requirement", actual, "demand", "consensus_plan"),
        _pair(sp[~sp["sku"].isin(finished)], "requirement", actual, "consumed", "part_requirement"),
        _pair(sp[sp["sku"].isin(made)], "planned_start", actual, "started", "production"),
        _pair(sp, "planned_receipts", actual, "supplied", "receipts"),
        _pair(sp, "projected_balance", actual, "net_stock", "balance"),
    ]
    out = pd.concat(frames, ignore_index=True)
    out = kpi_weeks(out)
    out = out[out["week"] <= max(ds.weeks)]
    return with_periods(out, ds).sort_values(["measure", "sku", "lag", "week"]).reset_index(drop=True)


def _actuals(ds: PilotDataset) -> pd.DataFrame:
    led = ds.table("tx_ledger")[["week", "sku", "receipts", "produced", "consumed", "closing"]]
    inv = ds.table("tx_inventory")[["week", "sku", "backlog"]]
    dem = ds.table("tx_demand")[["week", "sku", "actual"]].rename(columns={"actual": "demand"})
    started = ds.table("tx_allocation").groupby(["week", "sku"], as_index=False)["started"].sum()
    out = (led.merge(inv, on=["week", "sku"]).merge(dem, on=["week", "sku"], how="left")
              .merge(started, on=["week", "sku"], how="left"))
    out["supplied"] = out["receipts"] + out["produced"]
    out["net_stock"] = out["closing"] - out["backlog"]
    return out.fillna({"demand": 0.0, "started": 0.0})


def _pair(plan: pd.DataFrame, plan_col: str, actual: pd.DataFrame, actual_col: str, measure: str) -> pd.DataFrame:
    p = plan[["week", "sku", "lag", plan_col]].rename(columns={plan_col: "planned"})
    m = p.merge(actual[["week", "sku", actual_col]].rename(columns={actual_col: "actual"}), on=["week", "sku"])
    return m.assign(measure=measure)[["week", "sku", "measure", "lag", "planned", "actual"]]


def plans_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        err = (g["planned"] - g["actual"]).abs()
        level = g.name[0] != "balance"                    # a balance can be negative: report error only
        return pd.Series({
            "weeks": g["week"].nunique(),
            "planned": g["planned"].sum(), "actual": g["actual"].sum(),
            "accuracy": 1 - ratio(err, g["actual"]) if level else float("nan"),
            "bias": ratio(g["planned"], g["actual"]) if level else float("nan"),
            "mean_abs_error": err.mean(),
        })
    keys = ["measure", "lag", *by]
    return weekly.groupby(keys).apply(agg, include_groups=False).reset_index()


def plan_stability(ds: PilotDataset) -> pd.DataFrame:
    """How much the POR's planned starts for a week move between consecutive plans (by SKU)."""
    if not ds.has("tx_supply_plan"):
        return pd.DataFrame(columns=["sku", "mean_abs_change", "mean_planned", "nervousness"])
    sp = ds.table("tx_supply_plan")[["week_made", "target_week", "sku", "planned_start"]]
    prev = sp.assign(week_made=sp["week_made"] + 1).rename(columns={"planned_start": "previous"})
    m = sp.merge(prev, on=["week_made", "target_week", "sku"])
    m = m[(m["planned_start"] > 0) | (m["previous"] > 0)]
    m = m.assign(change=(m["planned_start"] - m["previous"]).abs())
    g = m.groupby("sku").agg(mean_abs_change=("change", "mean"), mean_planned=("planned_start", "mean"))
    g["nervousness"] = g["mean_abs_change"] / g["mean_planned"].where(g["mean_planned"] > 0)
    return g.reset_index()


def sop_summary(ds: PilotDataset) -> pd.DataFrame:
    """S&OP lever use: decisions, quantity and cost per lever and target."""
    if not ds.has("tx_sop_decisions") or ds.table("tx_sop_decisions").empty:
        return pd.DataFrame(columns=["lever", "target", "decisions", "quantity", "cost"])
    d = ds.table("tx_sop_decisions")
    return d.groupby(["lever", "target"]).agg(decisions=("cycle_week", "size"), quantity=("quantity", "sum"),
                                              cost=("cost", "sum")).reset_index()
