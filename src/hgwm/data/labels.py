"""Operator labels: what each learned operator must predict. [DOC §5.2, Appendix B]

  allocation          week x line x product: requested -> allocated (+ limiting material)
  realised production week x made SKU: allocated -> started (throughput loss)
  yield               week x made SKU: good / started
  lead time           purchase order: weeks from placement to receipt, quantity received,
                      expedited or not

Labels are taken from what the week REALISED; they are never model inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.data.orders import PO_ID, match_orders
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import NS, RES, NetworkSchema

_EXPEDITE_KEY = ["sku", "supplier", "promised_week", "qty_ordered"]


def production_labels(ds: PilotDataset, graph: StaticGraph, schema: NetworkSchema) -> pd.DataFrame:
    """Allocation, realised-production and yield labels for every week x line x made SKU."""
    for name in ("tx_allocation", "tx_production"):
        if not ds.has(name):
            raise DatasetError(f"{name}.csv is required for production labels")
    alloc = ds.table("tx_allocation")
    alloc = alloc[alloc["week"] >= 1]
    prod = ds.table("tx_production")[["week", "line", "sku", "plan", "actual"]]
    out = alloc.merge(prod[prod["week"] >= 1], on=["week", "line", "sku"], how="left",
                      validate="one_to_one")
    if out["actual"].isna().any():
        raise DatasetError("tx_allocation rows without a matching tx_production row")
    out = out.rename(columns={"actual": "good"})
    out["limiting_material"] = out["limiting_material"].fillna("").astype(str)
    out["rationed"] = out["allocated"] < out["requested"]
    out["yield_label"] = np.where(out["started"] > 0, out["good"] / out["started"].where(out["started"] > 0, 1), np.nan)
    out["throughput_ratio"] = np.where(out["allocated"] > 0,
                                       out["started"] / out["allocated"].where(out["allocated"] > 0, 1), np.nan)
    out["node_id"] = [schema.node_id(NS, s) for s in out["sku"]]
    out["res_id"] = [schema.node_id(RES, line) for line in out["line"]]
    _check_production(out)
    cols = ["week", "line", "res_id", "sku", "node_id", "plan", "requested", "allocated",
            "limiting_material", "rationed", "started", "good", "yield_label", "throughput_ratio"]
    return out[cols].sort_values(["week", "line", "sku"]).reset_index(drop=True)


def _check_production(out: pd.DataFrame) -> None:
    checks = {
        "allocated > requested": out["allocated"] > out["requested"],
        "started > allocated": out["started"] > out["allocated"],
        "good > started": out["good"] > out["started"],
        "negative quantity": (out[["requested", "allocated", "started", "good"]] < 0).any(axis=1),
    }
    for what, bad in checks.items():
        if bad.any():
            sample = out.loc[bad, ["week", "line", "sku"]].head(3).to_dict("records")
            raise DatasetError(f"production labels: {what} in {int(bad.sum())} rows, e.g. {sample}")


def lead_time_labels(ds: PilotDataset, schema: NetworkSchema) -> pd.DataFrame:
    """One row per purchase order: placement, quote, receipt and expedite outcome.

    `censored` marks orders still open at the end of the history (no label yet).
    """
    orders = match_orders(ds)
    if PO_ID not in orders.columns:
        orders = orders.assign(**{PO_ID: [f"PO-{r.sku}-{r.week_placed}-{i}"
                                          for i, r in enumerate(orders.itertuples(index=False))]})
    orders = orders.merge(_expedites(ds, orders), on=PO_ID, how="left")
    out = pd.DataFrame({
        PO_ID: orders[PO_ID].astype(str),
        "week_placed": orders["week_placed"].astype(int),
        "sku": orders["sku"], "supplier": orders["supplier"],
        "node_id": [schema.node_id(NS, s) for s in orders["sku"]],
        "qty_ordered": orders["qty_ordered"].astype(float),
        "promised_week": orders["promised_week"].astype(int),
        "quoted_lt_wk": (orders["promised_week"] - orders["week_placed"]).astype(float),
        "week_received": orders["week_received"].astype(float),
        "qty_received": orders["qty_received"].astype(float),
    })
    out["censored"] = out["week_received"].isna()
    out["lead_time_wk"] = out["week_received"] - out["week_placed"]
    out["delay_vs_quote_wk"] = out["week_received"] - out["promised_week"]
    out["fill_ratio"] = out["qty_received"] / out["qty_ordered"]
    out["expedited"] = orders["expedite_week"].notna().to_numpy()
    out["expedite_week"] = orders["expedite_week"].astype(float).to_numpy()
    out["weeks_saved"] = orders["weeks_saved"].fillna(0).astype(float).to_numpy()
    out["expedite_cost"] = orders["expedite_cost"].fillna(0).astype(float).to_numpy()
    received = ~out["censored"]
    if (out.loc[received, "lead_time_wk"] < 0).any():
        raise DatasetError("lead-time labels: receipt before placement")
    return out.sort_values(["week_placed", "sku", PO_ID]).reset_index(drop=True)


def _expedites(ds: PilotDataset, orders: pd.DataFrame) -> pd.DataFrame:
    cols = [PO_ID, "expedite_week", "weeks_saved", "expedite_cost"]
    if not ds.has("tx_expedites") or ds.table("tx_expedites").empty:
        return pd.DataFrame(columns=cols).astype({PO_ID: str})
    ex = ds.table("tx_expedites")
    if PO_ID not in ex.columns:
        ex = _attach_po_id(ex, orders)
    out = pd.DataFrame({PO_ID: ex[PO_ID].astype(str), "expedite_week": ex["week"],
                        "weeks_saved": ex["old_arrival_week"] - ex["new_arrival_week"],
                        "expedite_cost": ex["cost"]})
    if out[PO_ID].duplicated().any():
        raise DatasetError("tx_expedites.csv: an order is expedited twice")
    return out


def _attach_po_id(ex: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Older data: link expedites to orders on (sku, supplier, promised week, qty)."""
    candidates = ex.reset_index().merge(orders[_EXPEDITE_KEY + ["week_placed", PO_ID]], on=_EXPEDITE_KEY)
    candidates = candidates[candidates["week_placed"] <= candidates["week"]]
    if candidates["index"].duplicated().any() or len(candidates) != len(ex):
        raise DatasetError("tx_expedites.csv: cannot link every expedite to exactly one order")
    return candidates.sort_values("index").reset_index(drop=True)
