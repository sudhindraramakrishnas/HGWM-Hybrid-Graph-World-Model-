"""Open orders and work-in-progress, bucketed by expected arrival. [DOC §3.2]

The pipeline P_t must be explicit state (Markov property): for every SKU, the
quantity expected to arrive k = 1..L weeks after the end of week t.

* Purchased items: purchase orders matched to goods receipts. An order is open
  from the week it is placed until the week it is received. Its bucket is the
  planner's view: k = promised_week - t (overdue orders sit in k = 1). The
  quantity is what was ordered — what will actually arrive is not yet known.
* Made components: production started in week s lands at assembly staging in
  s + lead time + transfer; it is in WIP until then.
* Finished goods enter stock in the week they are produced (no pipeline).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import DatasetError, PilotDataset

ORDER_KEY = ["sku", "supplier", "promised_week", "qty_ordered"]
PO_ID = "po_id"


def match_orders(ds: PilotDataset) -> pd.DataFrame:
    """One row per purchase order with its receipt (NaN if not yet received).

    Matches on the PO number when both tables carry one, else on
    (sku, supplier, promised week, quantity) as in the original pilot data.
    """
    po = ds.table("tx_purchase_orders")
    gr = ds.table("tx_goods_receipts")
    key = [PO_ID] if PO_ID in po.columns and PO_ID in gr.columns else ORDER_KEY
    for name, df in (("tx_purchase_orders", po), ("tx_goods_receipts", gr)):
        if df.duplicated(key).any():
            raise DatasetError(f"{name}.csv: cannot match orders, duplicate {key} rows")
    receipts = gr[key + ["week_received", "qty_received", "otif_flag"]]
    merged = po.merge(receipts, on=key, how="left", validate="one_to_one", indicator=True)
    orphans = len(gr) - int((merged["_merge"] == "both").sum())
    if orphans:
        raise DatasetError(f"{orphans} goods receipt(s) do not match any purchase order")
    late = merged["week_received"] < merged["week_placed"]
    if late.any():
        raise DatasetError("Goods received before the order was placed: "
                           f"{merged.loc[late, ORDER_KEY].head(3).to_dict('records')}")
    return merged.drop(columns="_merge")


def purchase_buckets(orders: pd.DataFrame, weeks: tuple[int, ...], n_buckets: int) -> pd.DataFrame:
    """Open purchase orders at the end of each week, by expected arrival bucket."""
    last = weeks[-1]
    rows = []
    for o in orders.itertuples(index=False):
        end = int(o.week_received) if not np.isnan(o.week_received) else last + 1
        for t in range(int(o.week_placed), min(end, last + 1)):
            k = int(np.clip(o.promised_week - t, 1, n_buckets))
            rows.append((t, o.sku, o.supplier, k, float(o.qty_ordered)))
    return pd.DataFrame(rows, columns=["week", "sku", "supplier", "k", "qty"])


def wip_lots(ds: PilotDataset, lead_eff: dict[str, int], make_components: set[str]) -> pd.DataFrame:
    """Made-component lots: start, good qty, planned and actual completion week.

    Uses tx_production_orders when present (actual completion can slip when the
    line is overloaded); otherwise assumes completion at start + lead time.
    """
    if ds.has("tx_production_orders"):
        po = ds.table("tx_production_orders")
        lots = po[po["sku"].isin(make_components) & (po["qty_good"] > 0)]
        return pd.DataFrame({"start": lots["start_week"], "sku": lots["sku"], "qty": lots["qty_good"],
                             "planned": lots["planned_completion_week"],
                             "actual": lots["actual_completion_week"]})
    prod = ds.table("tx_production")
    lots = prod[prod["sku"].isin(make_components) & (prod["actual"] > 0)]
    planned = lots["week"] + lots["sku"].map(lead_eff)
    return pd.DataFrame({"start": lots["week"], "sku": lots["sku"], "qty": lots["actual"],
                         "planned": planned, "actual": planned})


def wip_buckets(lots: pd.DataFrame, weeks: tuple[int, ...], n_buckets: int) -> pd.DataFrame:
    """Made components in WIP at the end of each week, by planned-arrival bucket."""
    last = weeks[-1]
    rows = []
    for lot in lots.itertuples(index=False):
        for t in range(int(lot.start), min(int(lot.actual), last + 1)):
            k = int(np.clip(lot.planned - t, 1, n_buckets))
            rows.append((t, lot.sku, "", k, float(lot.qty)))
    return pd.DataFrame(rows, columns=["week", "sku", "supplier", "k", "qty"])


def pipeline_buckets(ds: PilotDataset, lead_eff: dict[str, int],
                     n_buckets: int) -> tuple[pd.DataFrame, int]:
    """All pipeline (open POs + WIP) by week, SKU and bucket k = 1..n_buckets.

    n_buckets is fixed by the schema so every dataset has the same features;
    anything due further out is counted in the last bucket.
    """
    skus = ds.table("mdm_skus")
    non_finished = skus[skus["type"] != "finished"]
    make_components = set(non_finished.loc[non_finished["make_or_buy"] == "make", "sku"])
    orders = match_orders(ds)
    lots = wip_lots(ds, lead_eff, make_components)
    frames = [
        purchase_buckets(orders, ds.weeks, n_buckets),
        wip_buckets(lots, ds.weeks, n_buckets),
    ]
    buckets = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    return buckets, n_buckets
