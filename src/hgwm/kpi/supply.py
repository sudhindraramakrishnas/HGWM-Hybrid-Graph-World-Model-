"""Supply KPIs per purchase order and per supplier-week (by receipt week).

  on time          received no later than the promised week (placement + quoted LT)
  in full          received quantity >= ordered quantity
  OTIF             both
  fill rate        sum received / sum ordered
  within master LT realised lead time <= mdm_suppliers.nominal_lt_wk (stale master data
                   shows up here when suppliers re-quote)
  PO cycle time    weeks from placement to receipt
  open-PO exposure value of orders placed but not yet received, at the close of each week
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.data.orders import match_orders
from hgwm.kpi.common import kpi_weeks, ratio, with_periods


def purchase_orders(ds: PilotDataset) -> pd.DataFrame:
    """One row per received order (orders still open are left out)."""
    po = match_orders(ds).dropna(subset=["week_received"])
    master = ds.table("mdm_suppliers").drop_duplicates("supplier").set_index("supplier")["nominal_lt_wk"]
    out = po.assign(
        week=po["week_received"].astype(int),
        cycle_time_wk=po["week_received"] - po["week_placed"],
        quoted_lt_wk=po["promised_week"] - po["week_placed"],
        master_lt_wk=po["supplier"].map(master).astype(float),
        on_time=po["week_received"] <= po["promised_week"],
        in_full=po["qty_received"] >= po["qty_ordered"],
    )
    out["otif"] = out["on_time"] & out["in_full"]
    out["delay_vs_quote_wk"] = out["week_received"] - out["promised_week"]
    out["within_master_lt"] = out["cycle_time_wk"] <= out["master_lt_wk"]
    return kpi_weeks(out).reset_index(drop=True)


def supplier_weekly(ds: PilotDataset) -> pd.DataFrame:
    """Per supplier and receipt week, with open-PO exposure and expedites."""
    po = purchase_orders(ds)
    received = po.groupby(["week", "supplier"]).agg(
        orders_received=("on_time", "size"), on_time=("on_time", "sum"), in_full=("in_full", "sum"),
        otif=("otif", "sum"), qty_ordered=("qty_ordered", "sum"), qty_received=("qty_received", "sum"),
        cycle_time_sum=("cycle_time_wk", "sum"), within_master_lt=("within_master_lt", "sum"),
        delay_vs_quote_sum=("delay_vs_quote_wk", "sum")).reset_index()
    suppliers = sorted(ds.table("tx_purchase_orders")["supplier"].unique())
    grid = pd.MultiIndex.from_product([ds.weeks, suppliers], names=["week", "supplier"]).to_frame(index=False)
    out = grid.merge(received, on=["week", "supplier"], how="left").fillna(0.0)
    out = out.merge(open_po_exposure(ds), on=["week", "supplier"], how="left")
    out = out.merge(_expedites(ds), on=["week", "supplier"], how="left")
    out = out.fillna({"open_po_qty": 0.0, "open_po_value": 0.0, "expedites": 0.0, "expedite_cost": 0.0})
    return with_periods(out, ds).sort_values(["week", "supplier"]).reset_index(drop=True)


def open_po_exposure(ds: PilotDataset) -> pd.DataFrame:
    orders = match_orders(ds)
    cost = ds.table("mdm_skus").set_index("sku")["unit_cost"].astype(float)
    last = ds.weeks[-1]
    weeks = np.asarray(ds.weeks)
    rows = []
    for o in orders.itertuples(index=False):
        end = int(o.week_received) if not np.isnan(o.week_received) else last + 1
        open_weeks = weeks[(weeks >= o.week_placed) & (weeks < end)]
        value = float(o.qty_ordered) * cost[o.sku]
        rows += [(int(w), o.supplier, float(o.qty_ordered), value) for w in open_weeks]
    frame = pd.DataFrame(rows, columns=["week", "supplier", "open_po_qty", "open_po_value"])
    return frame.groupby(["week", "supplier"], as_index=False).sum()


def _expedites(ds: PilotDataset) -> pd.DataFrame:
    cols = ["week", "supplier", "expedites", "expedite_cost"]
    if not ds.has("tx_expedites") or ds.table("tx_expedites").empty:
        return pd.DataFrame(columns=cols).astype({"week": int, "supplier": str})
    ex = ds.table("tx_expedites")
    return ex.groupby(["week", "supplier"]).agg(expedites=("cost", "size"),
                                                expedite_cost=("cost", "sum")).reset_index()


def supplier_summary(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g: pd.DataFrame) -> pd.Series:
        n = g["orders_received"]
        return pd.Series({
            "weeks": g["week"].nunique(),
            "orders_received": n.sum(),
            "on_time_rate": ratio(g["on_time"], n),
            "in_full_rate": ratio(g["in_full"], n),
            "otif_rate": ratio(g["otif"], n),
            "fill_rate": ratio(g["qty_received"], g["qty_ordered"]),
            "avg_cycle_time_wk": ratio(g["cycle_time_sum"], n),
            "avg_delay_vs_quote_wk": ratio(g["delay_vs_quote_sum"], n),
            "within_master_lt_rate": ratio(g["within_master_lt"], n),
            "avg_open_po_value": g.groupby("week")["open_po_value"].sum().mean(),
            "expedites": g["expedites"].sum(),
            "expedite_cost": g["expedite_cost"].sum(),
        })
    return weekly.groupby(by).apply(agg, include_groups=False).reset_index()
