"""Transactional tables -> weekly panels, one per node type. [DOC §4.2, GUIDE Phase 2]

Each panel row is the observation at the CLOSE of week t for one node:
state (inventory, backlog, pipeline by bucket, remaining capacity), the week's
exogenous values (demand, forecast, availability, OTIF, yield) and the exact
static + multi-hop features. Actions (production plan, orders) and operator
labels are NOT here: they belong to the training triples.

Graph-level exogenous series (commodity prices, freight, fuel) go to `global_`.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.data.orders import match_orders, pipeline_buckets
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.features import effective_lead_time, multihop_dynamic, static_ns_features
from hgwm.graph.schema import DEM, NS, RES, SUP, SUPPLIES, NetworkSchema


@dataclass(frozen=True)
class Panels:
    by_type: Mapping[str, pd.DataFrame]   # node type -> (week, node_id, features...)
    global_: pd.DataFrame                 # week -> graph-level exogenous features
    n_buckets: int                        # pipeline buckets L
    reconciliation: pd.DataFrame          # data-quality differences (not fatal)


def build_panels(ds: PilotDataset, graph: StaticGraph, schema: NetworkSchema) -> Panels:
    lead_eff = effective_lead_time(ds, schema)
    buckets, n_buckets = pipeline_buckets(ds, lead_eff, schema.features.pipeline_buckets)
    ns_basic = _ns_basic(ds, graph, buckets, n_buckets)
    res_basic = _res_basic(ds, graph)
    dynamic = multihop_dynamic(ns_basic, res_basic, ds, graph, schema)

    static = static_ns_features(ds, graph, schema)
    # tx_pipeline.in_transit_qty is kept for reconciliation only: in the pilot data it
    # records what WILL be received (future supplier shortfalls), which would leak.
    ns = (ns_basic.drop(columns="in_transit").merge(static, on="node_id")
          .merge(dynamic, on=["week", "node_id"]))
    d2b = dynamic[["week", "node_id", "dist_to_binding"]]
    panels = {
        NS: ns,
        RES: res_basic.merge(d2b, on=["week", "node_id"]),
        SUP: _sup_panel(ds, graph, schema, buckets).merge(d2b, on=["week", "node_id"]),
        DEM: _dem_panel(ds, graph).merge(d2b, on=["week", "node_id"]),
    }
    panels = {t: _finalise(p) for t, p in panels.items()}
    return Panels(
        by_type=MappingProxyType(panels),
        global_=_global_panel(ds, schema),
        n_buckets=n_buckets,
        reconciliation=reconcile(ds, graph, ns_basic),
    )


# --------------------------------------------------------------------------- per type

def _grid(weeks: tuple[int, ...], node_ids: tuple[str, ...], key_of: Mapping[str, str],
          key_name: str) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([weeks, node_ids], names=["week", "node_id"])
    grid = idx.to_frame(index=False)
    grid[key_name] = grid["node_id"].map(key_of)
    return grid


def _require_complete(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = df[cols].isna().any(axis=1)
    if missing.any():
        sample = df.loc[missing, ["week", "node_id"]].head(3).to_dict("records")
        raise DatasetError(f"{what}: missing values for {int(missing.sum())} node-weeks, e.g. {sample}")


def _ns_basic(ds: PilotDataset, graph: StaticGraph, buckets: pd.DataFrame,
              n_buckets: int) -> pd.DataFrame:
    grid = _grid(ds.weeks, graph.node_ids[NS], graph.key_of, "sku")
    inv = ds.table("tx_inventory")[["week", "sku", "on_hand", "backlog"]]
    pipe = ds.table("tx_pipeline").rename(columns={"in_transit_qty": "in_transit"})
    out = grid.merge(inv, on=["week", "sku"], how="left").merge(pipe, on=["week", "sku"], how="left")
    _require_complete(out, ["on_hand", "backlog", "in_transit"], "tx_inventory/tx_pipeline")

    demand = ds.table("tx_demand").rename(columns={"actual": "demand_actual"})
    out = out.merge(demand, on=["week", "sku"], how="left")
    out[["forecast", "demand_actual"]] = out[["forecast", "demand_actual"]].fillna(0.0)
    out = out.merge(ds.table("tx_yield"), on=["week", "sku"], how="left")
    out["yield"] = out["yield"].fillna(1.0)        # bought items: no process loss
    out = out.merge(_safety_stock(ds, graph), on=["week", "sku"], how="left")
    _require_complete(out, ["safety_stock"], "safety stock")

    wide = (buckets.groupby(["week", "sku", "k"])["qty"].sum().unstack("k")
            .reindex(columns=range(1, n_buckets + 1), fill_value=0.0))
    wide.columns = [f"pipe_k{k}" for k in wide.columns]
    out = out.merge(wide.reset_index(), on=["week", "sku"], how="left")
    pipe_cols = [f"pipe_k{k}" for k in range(1, n_buckets + 1)]
    out[pipe_cols] = out[pipe_cols].fillna(0.0)
    out["pipeline_open_qty"] = out[pipe_cols].sum(axis=1)
    return out.drop(columns="sku")


def _safety_stock(ds: PilotDataset, graph: StaticGraph) -> pd.DataFrame:
    """Time-varying safety stock if the GNN feature table provides it, else master data."""
    if ds.has("gnn_node_week_features"):
        f = ds.table("gnn_node_week_features")
        ss = f[f["node_id"].isin(graph.node_ids[NS])][["week", "node_id", "safety_stock"]]
        return ss.assign(sku=ss["node_id"].map(graph.key_of)).drop(columns="node_id")
    policy = ds.table("mdm_inventory_policy")[["sku", "safety_stock"]]
    return pd.DataFrame({"week": ds.weeks}).merge(policy, how="cross")


def _res_basic(ds: PilotDataset, graph: StaticGraph) -> pd.DataFrame:
    grid = _grid(ds.weeks, graph.node_ids[RES], graph.key_of, "line")
    cap = ds.table("tx_capacity")
    if "available_capacity" not in cap.columns:          # older data: no outages recorded
        cap = cap.assign(available_capacity=cap["nominal_capacity"])
    if "overtime_capacity" not in cap.columns:           # data before the S&OP cycle (Phase 0d)
        cap = cap.assign(overtime_capacity=0)
    out = grid.merge(cap, on=["week", "line"], how="left")
    _require_complete(out, ["nominal_capacity", "used", "available_capacity"], "tx_capacity")
    mdm = ds.table("mdm_lines").set_index("line")["capacity_per_wk"]
    nominal = out["nominal_capacity"].astype(float)
    available = out["available_capacity"].astype(float)
    # Utilization is measured against what was AVAILABLE, so a stopped line counts as binding.
    out["utilization"] = np.where(available > 0, out["used"] / available.where(available > 0, 1.0), 1.0)
    overtime = out["overtime_capacity"].astype(float)
    # Stoppages are judged on capacity before S&OP overtime; overtime is its own (start-known) column.
    out["outage_share"] = np.where(nominal > 0, (1 - (available - overtime) / nominal.where(nominal > 0, 1.0))
                                   .clip(lower=0.0), 0.0)
    out["remaining_capacity"] = available - out["used"]
    out["capacity_mdm"] = out["line"].map(mdm).astype(float)
    return out.drop(columns="line")


def _sup_panel(ds: PilotDataset, graph: StaticGraph, schema: NetworkSchema,
               buckets: pd.DataFrame) -> pd.DataFrame:
    grid = _grid(ds.weeks, graph.node_ids[SUP], graph.key_of, "supplier")
    perf = ds.table("tx_supplier_performance")
    out = grid.merge(perf, on=["week", "supplier"], how="left")
    _require_complete(out, ["availability", "otif"], "tx_supplier_performance")
    master = ds.table("mdm_suppliers").drop_duplicates("supplier").set_index("supplier")   # one row per part
    out["nominal_lt_wk"] = out["supplier"].map(master["nominal_lt_wk"]).astype(float)
    out = out.merge(_quoted_lead_time(ds), on=["week", "supplier"], how="left")
    out["quoted_lt_wk"] = out["quoted_lt_wk"].fillna(out["nominal_lt_wk"])   # no quotes: master data
    out["order_cost"] = out["supplier"].map(master["order_cost"]).astype(float)
    n_skus = pd.Series([graph.key_of[s] for s, _, _ in graph.edge_pairs(SUPPLIES)]).value_counts()
    out["n_skus_supplied"] = out["supplier"].map(n_skus).fillna(0).astype(float)

    open_po = buckets[buckets["supplier"] != ""].groupby(["week", "supplier"])["qty"].sum()
    out = out.merge(open_po.rename("open_po_qty").reset_index(), on=["week", "supplier"], how="left")
    out["open_po_qty"] = out["open_po_qty"].fillna(0.0)
    out = out.merge(_trailing_supplier(ds, schema), on=["week", "supplier"], how="left")
    out["lt_realised_trailing"] = out["lt_realised_trailing"].fillna(out["nominal_lt_wk"])
    out[["fill_rate_trailing", "otif_realised_trailing"]] = (
        out[["fill_rate_trailing", "otif_realised_trailing"]].fillna(1.0))
    return out.drop(columns="supplier")


def _quoted_lead_time(ds: PilotDataset) -> pd.DataFrame:
    """The supplier's current quoted lead time (may differ from stale master data)."""
    if ds.has("tx_supplier_quotes"):
        return ds.table("tx_supplier_quotes")[["week", "supplier", "quoted_lt_wk"]]
    return pd.DataFrame({"week": pd.Series(dtype=int), "supplier": pd.Series(dtype=str),
                         "quoted_lt_wk": pd.Series(dtype=float)})


def _trailing_supplier(ds: PilotDataset, schema: NetworkSchema) -> pd.DataFrame:
    """Trailing-window realised lead time, fill rate and OTIF from receipts seen so far."""
    window = schema.features.trailing_window_weeks
    orders = match_orders(ds).dropna(subset=["week_received"])
    orders = orders[orders["week_received"] <= ds.weeks[-1]]
    orders = orders.assign(week=orders["week_received"].astype(int),
                           lt=orders["week_received"] - orders["week_placed"])
    weekly = orders.groupby(["supplier", "week"]).agg(
        ordered=("qty_ordered", "sum"), received=("qty_received", "sum"),
        lt_sum=("lt", "sum"), n=("lt", "size"), hits=("otif_flag", "sum"))
    frames = []
    for supplier, grp in weekly.groupby(level="supplier"):
        g = grp.droplevel("supplier").reindex(ds.weeks, fill_value=0).rolling(window, min_periods=1).sum()
        frames.append(pd.DataFrame({
            "week": ds.weeks, "supplier": supplier,
            "lt_realised_trailing": (g["lt_sum"] / g["n"].replace(0, np.nan)).ffill().to_numpy(),
            "fill_rate_trailing": (g["received"] / g["ordered"].replace(0, np.nan)).ffill().to_numpy(),
            "otif_realised_trailing": (g["hits"] / g["n"].replace(0, np.nan)).ffill().to_numpy(),
        }))
    if not frames:
        return pd.DataFrame(columns=["week", "supplier", "lt_realised_trailing",
                                     "fill_rate_trailing", "otif_realised_trailing"])
    return pd.concat(frames, ignore_index=True)


def _dem_panel(ds: PilotDataset, graph: StaticGraph) -> pd.DataFrame:
    grid = _grid(ds.weeks, graph.node_ids[DEM], graph.key_of, "sku")
    demand = ds.table("tx_demand").rename(columns={"actual": "demand_actual"})
    out = grid.merge(demand, on=["week", "sku"], how="left")
    _require_complete(out, ["forecast", "demand_actual"], "tx_demand")
    return out.drop(columns="sku")


def _global_panel(ds: PilotDataset, schema: NetworkSchema) -> pd.DataFrame:
    prices = ds.table("tx_prices").pivot(index="week", columns="commodity", values="price")
    missing = set(schema.commodities) - set(prices.columns)
    if missing:
        raise DatasetError(f"tx_prices.csv has no series for commodity {sorted(missing)}")
    out = prices[list(schema.commodities)].add_prefix("price_").reindex(ds.weeks)
    freight = ds.table("tx_freight").groupby("week")[["freight_index", "fuel_index"]].mean()
    out = out.join(freight.reindex(ds.weeks)).rename_axis("week").reset_index()
    if out.isna().any().any():
        raise DatasetError("tx_prices/tx_freight do not cover every week")
    return out


def _finalise(panel: pd.DataFrame) -> pd.DataFrame:
    ordered = panel.sort_values(["week", "node_id"]).reset_index(drop=True)
    feature_cols = [c for c in ordered.columns if c not in ("week", "node_id")]
    ordered[feature_cols] = ordered[feature_cols].astype(float)
    return ordered


# --------------------------------------------------------------------------- data quality

def reconcile(ds: PilotDataset, graph: StaticGraph, ns_basic: pd.DataFrame) -> pd.DataFrame:
    """Cross-table consistency checks. Differences are reported, not fatal."""
    rows = []
    ns = ns_basic.assign(sku=ns_basic["node_id"].map(graph.key_of))
    diff = ns[~np.isclose(ns["pipeline_open_qty"], ns["in_transit"])]
    rows += [("pipeline_open_qty_vs_tx_pipeline", f"week={r.week}|sku={r.sku}",
              r.in_transit, r.pipeline_open_qty) for r in diff.itertuples(index=False)]

    prod = ds.table("tx_production").groupby(["week", "line"])["actual"].sum().rename("produced")
    cap = ds.table("tx_capacity").merge(prod.reset_index(), on=["week", "line"], how="left")
    cap_diff = cap[(cap["produced"].fillna(0) > 0) & (cap["used"] == 0)]
    rows += [("capacity_used_zero_but_produced", f"week={r.week}|line={r.line}", r.produced, r.used)
             for r in cap_diff.itertuples(index=False)]

    y = ds.table("tx_production")[["week", "sku", "yield"]].merge(
        ds.table("tx_yield"), on=["week", "sku"], suffixes=("_production", "_tx_yield"))
    y_diff = y[~np.isclose(y["yield_production"], y["yield_tx_yield"], atol=1e-3)]
    rows += [("yield_production_vs_tx_yield", f"week={r.week}|sku={r.sku}",
              r.yield_production, r.yield_tx_yield) for r in y_diff.itertuples(index=False)]
    return pd.DataFrame(rows, columns=["check", "key", "expected", "actual"])
