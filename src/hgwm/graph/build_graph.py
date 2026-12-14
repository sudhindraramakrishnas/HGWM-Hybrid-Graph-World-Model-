"""Compile master data into a static heterogeneous graph. [DOC §4.1]

Master data is the wiring of the network. The compiler:
  1. derives typed nodes and edges from the `mdm_*` tables (source of truth),
  2. assigns stable integer indices per node type, sorted by business key,
  3. sorts every edge set by destination (cheap neighbour aggregation),
  4. computes BOM low-level codes with Kahn's topological sort (rejects cycles).

The result is framework-neutral (NumPy). `snapshots.py` turns it into tensors.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.graph.schema import (
    COMPONENT_OF, CONSUMES, DEM, NS, RES, SERVES, SUP, SUPPLIES, NetworkSchema,
)


class BomCycleError(DatasetError):
    """The bill of materials contains a cycle."""


@dataclass(frozen=True)
class EdgeSet:
    relation: str
    src_type: str
    dst_type: str
    src: np.ndarray   # int64 indices into node_ids[src_type]
    dst: np.ndarray   # int64 indices into node_ids[dst_type]
    attr: np.ndarray  # float32 edge attribute (qty_per for BOM, else 1)


@dataclass(frozen=True)
class StaticGraph:
    node_ids: Mapping[str, tuple[str, ...]]
    node_index: Mapping[str, Mapping[str, int]]
    edges: Mapping[str, EdgeSet]
    key_of: Mapping[str, str]        # node_id -> business key (sku / line / supplier)
    bom_level: Mapping[str, int]     # sku -> BOM low-level code (finished = 0)

    def edge_pairs(self, relation: str) -> list[tuple[str, str, float]]:
        """Edges of one relation as (src_id, dst_id, attr) — handy for checks."""
        e = self.edges[relation]
        src_ids, dst_ids = self.node_ids[e.src_type], self.node_ids[e.dst_type]
        return [(src_ids[s], dst_ids[d], float(a)) for s, d, a in zip(e.src, e.dst, e.attr)]


def build_static_graph(ds: PilotDataset, schema: NetworkSchema) -> StaticGraph:
    skus = ds.table("mdm_skus")
    raw_edges = _derive_edges(ds, schema)
    nodes = _derive_nodes(ds, schema, raw_edges)
    node_ids = {t: tuple(sorted(ids)) for t, ids in nodes.items()}
    _check_unique_ids(node_ids)
    node_index = {t: MappingProxyType({nid: i for i, nid in enumerate(ids)})
                  for t, ids in node_ids.items()}
    edges = {rel: _to_edge_set(rel, schema, rows, node_index)
             for rel, rows in raw_edges.items()}
    key_of = _business_keys(nodes, schema)
    levels = bom_levels(list(skus["sku"]), ds.table("mdm_bom"))
    return StaticGraph(
        node_ids=MappingProxyType(node_ids),
        node_index=MappingProxyType(node_index),
        edges=MappingProxyType(edges),
        key_of=MappingProxyType(key_of),
        bom_level=MappingProxyType(levels),
    )


def bom_levels(skus: Iterable[str], bom: pd.DataFrame) -> dict[str, int]:
    """Low-level code per SKU: 0 for top items, parent level + 1 for children.

    Kahn's algorithm from the top of the BOM down; a leftover node proves a cycle.
    """
    skus = list(skus)
    children: dict[str, list[str]] = {s: [] for s in skus}
    n_parents = {s: 0 for s in skus}
    for row in bom.itertuples(index=False):
        children[row.parent_sku].append(row.child_sku)
        n_parents[row.child_sku] += 1
    level = {s: 0 for s in skus}
    queue = deque(s for s in skus if n_parents[s] == 0)
    remaining = dict(n_parents)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in children[node]:
            level[child] = max(level[child], level[node] + 1)
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if visited != len(skus):
        stuck = sorted(s for s, n in remaining.items() if n > 0)
        raise BomCycleError(f"BOM has a cycle involving {stuck}")
    return level


def compare_with_gnn_edges(graph: StaticGraph, gnn_edges: pd.DataFrame) -> pd.DataFrame:
    """Differences between derived edges and a provided gnn_edges.csv (empty = consistent)."""
    derived = {(s, d, rel): a for rel in graph.edges for s, d, a in graph.edge_pairs(rel)}
    given = {(r.src_node, r.dst_node, r.relation): float(r.attr_qty)
             for r in gnn_edges.itertuples(index=False)}
    rows = []
    for key in sorted(set(derived) | set(given)):
        if key not in given:
            rows.append((*key, "missing_in_file", derived[key], np.nan))
        elif key not in derived:
            rows.append((*key, "missing_in_master_data", np.nan, given[key]))
        elif not np.isclose(derived[key], given[key]):
            rows.append((*key, "attr_mismatch", derived[key], given[key]))
    return pd.DataFrame(rows, columns=["src_node", "dst_node", "relation", "issue",
                                       "derived_attr", "file_attr"])


# --------------------------------------------------------------------------- helpers

def _derive_edges(ds: PilotDataset, schema: NetworkSchema) -> dict[str, list[tuple[str, str, float]]]:
    skus = ds.table("mdm_skus")
    ns = lambda k: schema.node_id(NS, k)  # noqa: E731
    component_of = [(ns(r.child_sku), ns(r.parent_sku), float(r.qty_per))
                    for r in ds.table("mdm_bom").itertuples(index=False)]
    consumes = [(ns(r.sku), schema.node_id(RES, r.line_or_supplier), 1.0)
                for r in skus.itertuples(index=False) if r.make_or_buy == "make"]
    serves = [(ns(r.sku), schema.node_id(DEM, r.sku), 1.0)
              for r in skus.itertuples(index=False) if r.type == "finished"]
    return {COMPONENT_OF: component_of, CONSUMES: consumes,
            SUPPLIES: _supply_edges(ds, schema), SERVES: serves}


def _supply_edges(ds: PilotDataset, schema: NetworkSchema) -> list[tuple[str, str, float]]:
    """Union of SKU-side (line_or_supplier) and supplier-side (supplies_sku) links."""
    skus = ds.table("mdm_skus")
    pairs = {(r.line_or_supplier, r.sku) for r in skus.itertuples(index=False)
             if r.make_or_buy == "buy"}
    pairs |= {(r.supplier, r.supplies_sku)
              for r in ds.table("mdm_suppliers").itertuples(index=False)
              if r.supplies_sku != "-"}
    made = set(skus.loc[skus["make_or_buy"] == "make", "sku"])
    conflict = sorted(sku for _, sku in pairs if sku in made)
    if conflict:
        raise DatasetError(f"Supplier listed for made SKU(s) {conflict}")
    return [(schema.node_id(SUP, s), schema.node_id(NS, k), 1.0) for s, k in sorted(pairs)]


def _derive_nodes(ds: PilotDataset, schema: NetworkSchema,
                  raw_edges: Mapping[str, list]) -> dict[str, list[str]]:
    skus = ds.table("mdm_skus")
    linked = {src for src, _, _ in raw_edges[SUPPLIES]}
    all_sups = [schema.node_id(SUP, s) for s in ds.table("mdm_suppliers")["supplier"].drop_duplicates()]
    sups = all_sups if schema.include_unlinked_suppliers else [s for s in all_sups if s in linked]
    return {
        NS: [schema.node_id(NS, s) for s in skus["sku"]],
        RES: [schema.node_id(RES, line) for line in ds.table("mdm_lines")["line"]],
        SUP: sups,
        DEM: [schema.node_id(DEM, s) for s in skus.loc[skus["type"] == "finished", "sku"]],
    }


def _check_unique_ids(node_ids: Mapping[str, tuple[str, ...]]) -> None:
    seen: dict[str, str] = {}
    for node_type, ids in node_ids.items():
        for nid in ids:
            if nid in seen:
                raise DatasetError(f"Node id {nid!r} used by types {seen[nid]} and {node_type}")
            seen[nid] = node_type


def _to_edge_set(relation: str, schema: NetworkSchema, rows: list[tuple[str, str, float]],
                 node_index: Mapping[str, Mapping[str, int]]) -> EdgeSet:
    spec = schema.relations[relation]
    src_idx, dst_idx = node_index[spec.src], node_index[spec.dst]
    triples = []
    for src, dst, attr in rows:
        if src not in src_idx or dst not in dst_idx:
            raise DatasetError(f"Edge {src}->{dst} ({relation}) references an unknown node")
        triples.append((src_idx[src], dst_idx[dst], attr))
    if len(set((s, d) for s, d, _ in triples)) != len(triples):
        raise DatasetError(f"Duplicate edges in relation '{relation}'")
    triples.sort(key=lambda t: (t[1], t[0]))
    arr = np.array(triples, dtype=np.float64).reshape(-1, 3)
    return EdgeSet(relation=relation, src_type=spec.src, dst_type=spec.dst,
                   src=arr[:, 0].astype(np.int64), dst=arr[:, 1].astype(np.int64),
                   attr=arr[:, 2].astype(np.float32))


def _business_keys(nodes: Mapping[str, list[str]], schema: NetworkSchema) -> dict[str, str]:
    keys = {}
    for node_type, ids in nodes.items():
        prefix = schema.node_types[node_type].id_prefix
        keys.update({nid: nid[len(prefix):] for nid in ids})
    return keys
