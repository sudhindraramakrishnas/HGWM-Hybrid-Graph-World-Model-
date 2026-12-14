"""Exact multi-hop node features: deterministic functions of graph + state. [DOC §4.3]

No learning happens here. These features carry long-range structure into the
encoder so that 1-3 message-passing layers are enough:

static (per ns node)
    tier_depth, lead_time_eff, single_source, n_suppliers, explode_total,
    n_demand_streams, is_finished, is_make, unit_cost
dynamic (per node and week, see `multihop_dynamic`)
    exploded_requirement  BOM-exploded requirement from the finished-goods forecast
    demand_exposure_value value of finished demand that depends on this node
    cover_weeks           (on hand + open pipeline) / weekly requirement
    dist_to_binding       hops to the nearest line at/above binding utilization
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Iterable, Mapping

import networkx as nx
import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import NS, RES, SUPPLIES, NetworkSchema

Children = Mapping[str, tuple[tuple[str, float], ...]]


def bom_children(bom: pd.DataFrame) -> Children:
    """parent -> ((child, qty_per), ...) from an mdm_bom-shaped frame."""
    out: dict[str, list[tuple[str, float]]] = {}
    for row in bom.itertuples(index=False):
        out.setdefault(row.parent_sku, []).append((row.child_sku, float(row.qty_per)))
    return MappingProxyType({p: tuple(c) for p, c in out.items()})


def bom_explode(sku: str, children: Children,
                stop_at: frozenset[str] = frozenset()) -> dict[str, float]:
    """Total quantity of every descendant needed for one unit of `sku`.

    Recursion does not descend below items in `stop_at` (e.g. bought items whose
    own sub-components are the supplier's concern). Cycles are rejected upstream
    by `bom_levels`; a depth guard protects direct callers.
    """
    totals: dict[str, float] = {}
    max_depth = 1 + sum(len(c) for c in children.values())

    def walk(node: str, mult: float, depth: int) -> None:
        if depth > max_depth:
            raise ValueError(f"BOM recursion exceeded depth {max_depth}; cycle at {node}?")
        if node != sku and node in stop_at:
            return
        for child, qty in children.get(node, ()):
            totals[child] = totals.get(child, 0.0) + mult * qty
            walk(child, mult * qty, depth + 1)

    walk(sku, 1.0, 0)
    return totals


def explosion_table(ds: PilotDataset) -> pd.DataFrame:
    """Rows = finished SKUs, columns = all SKUs: qty of column per unit of row.

    A finished SKU needs 1 of itself; bought items are explosion leaves.
    """
    skus = ds.table("mdm_skus")
    finished = list(skus.loc[skus["type"] == "finished", "sku"])
    bought = frozenset(skus.loc[skus["make_or_buy"] == "buy", "sku"])
    children = bom_children(ds.table("mdm_bom"))
    rows = {}
    for fg in finished:
        exploded = bom_explode(fg, children, stop_at=bought)
        rows[fg] = {s: (1.0 if s == fg else exploded.get(s, 0.0)) for s in skus["sku"]}
    return pd.DataFrame.from_dict(rows, orient="index")


def effective_lead_time(ds: PilotDataset, schema: NetworkSchema) -> dict[str, int]:
    """Replenishment lead time: make components add the manufacturing transfer."""
    skus = ds.table("mdm_skus")
    return {r.sku: int(r.lead_time_wk) + (schema.mfg_transfer_wk
                                           if r.make_or_buy == "make" and r.type != "finished" else 0)
            for r in skus.itertuples(index=False)}


def static_ns_features(ds: PilotDataset, graph: StaticGraph,
                       schema: NetworkSchema) -> pd.DataFrame:
    skus = ds.table("mdm_skus").set_index("sku")
    expl = explosion_table(ds)
    lead_eff = effective_lead_time(ds, schema)
    supplier_count = pd.Series([graph.key_of[d] for _, d, _ in graph.edge_pairs(SUPPLIES)],
                               dtype=str).value_counts()
    rows = []
    for node_id in graph.node_ids[NS]:
        sku = graph.key_of[node_id]
        rec = skus.loc[sku]
        is_make = rec["make_or_buy"] == "make"
        is_finished = rec["type"] == "finished"
        n_sup = int(supplier_count.get(sku, 0))
        rows.append({
            "node_id": node_id,
            "is_finished": float(is_finished),
            "is_make": float(is_make),
            "unit_cost": float(rec["unit_cost"]),
            "tier_depth": float(graph.bom_level[sku]),
            "lead_time_eff": float(lead_eff[sku]),
            "n_suppliers": float(n_sup),
            "single_source": float(not is_make and n_sup == 1),
            "explode_total": float(expl[sku].sum()),
            "n_demand_streams": float((expl[sku] > 0).sum()),
        })
    return pd.DataFrame(rows)


def hop_distances(graph: StaticGraph) -> Mapping[str, Mapping[str, int]]:
    """All-pairs hop distances on the undirected version of the static graph."""
    g = nx.Graph()
    for ids in graph.node_ids.values():
        g.add_nodes_from(ids)
    for rel in graph.edges:
        g.add_edges_from((s, d) for s, d, _ in graph.edge_pairs(rel))
    return MappingProxyType({src: MappingProxyType(dict(lengths))
                             for src, lengths in nx.all_pairs_shortest_path_length(g)})


def distance_to_binding(dist: Mapping[str, Mapping[str, int]], binding: Iterable[str],
                        no_binding: int) -> dict[str, int]:
    """Hops from every node to the nearest binding resource (or `no_binding`)."""
    binding = list(binding)
    out = {}
    for node, lengths in dist.items():
        reach = [lengths[b] for b in binding if b in lengths]
        out[node] = min(min(reach), no_binding) if reach else no_binding
    return out


def multihop_dynamic(ns_basic: pd.DataFrame, res_basic: pd.DataFrame, ds: PilotDataset,
                     graph: StaticGraph, schema: NetworkSchema) -> pd.DataFrame:
    """Week x node dynamic multi-hop features for every node type.

    `ns_basic` needs columns week, node_id, on_hand, pipeline_open_qty, forecast,
    demand_actual; `res_basic` needs week, node_id, utilization.
    """
    settings = schema.features
    expl = explosion_table(ds)
    finished = list(expl.index)
    unit_cost = ds.table("mdm_skus").set_index("sku")["unit_cost"].astype(float)
    sku_of = {nid: graph.key_of[nid] for nid in graph.node_ids[NS]}

    fg_rows = ns_basic[ns_basic["node_id"].map(sku_of).isin(finished)]
    fc = fg_rows.pivot(index="week", columns="node_id", values="forecast").rename(columns=sku_of)
    dm = fg_rows.pivot(index="week", columns="node_id", values="demand_actual").rename(columns=sku_of)
    requirement = fc[finished] @ expl.loc[finished]                      # week x sku
    exposure = (dm[finished] * unit_cost[finished]) @ (expl.loc[finished] > 0).astype(float)

    dist = hop_distances(graph)
    util = res_basic.pivot(index="week", columns="node_id", values="utilization")
    rows = []
    for week in sorted(ns_basic["week"].unique()):
        binding = [r for r in graph.node_ids[RES] if util.loc[week, r] >= settings.binding_utilization]
        d2b = distance_to_binding(dist, binding, settings.no_binding_distance)
        for node_type, ids in graph.node_ids.items():
            for nid in ids:
                sku = sku_of.get(nid)
                rows.append({
                    "week": week, "node_id": nid,
                    "exploded_requirement": float(requirement.loc[week, sku]) if sku else 0.0,
                    "demand_exposure_value": float(exposure.loc[week, sku]) if sku else 0.0,
                    "dist_to_binding": float(d2b[nid]),
                })
    dyn = pd.DataFrame(rows)
    return _add_cover(dyn, ns_basic, settings.cover_cap_weeks)


def _add_cover(dyn: pd.DataFrame, ns_basic: pd.DataFrame, cap: float) -> pd.DataFrame:
    stock = ns_basic[["week", "node_id", "on_hand", "pipeline_open_qty"]]
    merged = dyn.merge(stock, on=["week", "node_id"], how="left")
    available = merged["on_hand"].fillna(0) + merged["pipeline_open_qty"].fillna(0)
    req = merged["exploded_requirement"]
    cover = np.where(req > 1e-9, available / req.where(req > 1e-9, 1.0), cap)
    is_ns = merged["on_hand"].notna()
    merged["cover_weeks"] = np.where(is_ns, np.minimum(cover, cap), 0.0)
    return merged.drop(columns=["on_hand", "pipeline_open_qty"])
