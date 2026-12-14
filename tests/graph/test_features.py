"""Exact multi-hop node features (no learning)."""
from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hgwm.graph.features import (
    bom_children,
    bom_explode,
    distance_to_binding,
    hop_distances,
    static_ns_features,
)


def test_bom_explode_pump_a(dataset):
    children = bom_children(dataset.table("mdm_bom"))
    assert bom_explode("A", children) == {"C": 1, "D": 1, "E": 1, "F": 1, "G": 3}


def test_bom_explode_stops_at_given_items(dataset):
    children = bom_children(dataset.table("mdm_bom"))
    assert bom_explode("A", children, stop_at=frozenset({"C"})) == {
        "C": 1, "D": 1, "E": 1, "F": 1, "G": 1,
    }


def test_static_ns_features(dataset, graph, schema):
    feats = static_ns_features(dataset, graph, schema).set_index("node_id")
    assert feats.loc["ns_D", "single_source"] == 1
    assert feats.loc["ns_C", "single_source"] == 0          # made, not bought
    assert feats.loc["ns_G", "tier_depth"] == 2
    assert feats.loc["ns_G", "explode_total"] == 6           # 3 per pump x 2 pumps
    assert feats.loc["ns_A", "n_demand_streams"] == 1
    assert feats.loc["ns_D", "n_demand_streams"] == 2
    assert feats.loc["ns_C", "lead_time_eff"] == 3           # make 2 + transfer 1


def test_distance_to_binding(graph):
    dist = hop_distances(graph)
    none_binding = distance_to_binding(dist, binding=[], no_binding=10)
    assert set(none_binding.values()) == {10}
    d = distance_to_binding(dist, binding=["res_Line1"], no_binding=10)
    assert d["res_Line1"] == 0
    assert d["ns_A"] == 1
    assert d["ns_C"] == 2        # C -> A -> Line1
    assert d["sup_S4"] == 3      # S4 -> D -> A -> Line1


# A random DAG BOM: explode must equal the sum over all paths of qty products.
@st.composite
def random_dag(draw):
    n = draw(st.integers(min_value=2, max_value=6))
    nodes = [f"N{i}" for i in range(n)]
    edges = []
    for parent in range(n):
        for child in range(parent + 1, n):
            if draw(st.booleans()):
                edges.append((nodes[parent], nodes[child], draw(st.integers(1, 3))))
    return nodes, edges


def _paths_total(root, edges):
    totals: dict[str, float] = {}

    def walk(node, mult):
        for parent, child, qty in edges:
            if parent == node:
                totals[child] = totals.get(child, 0) + mult * qty
                walk(child, mult * qty)

    walk(root, 1)
    return totals


@settings(max_examples=60, deadline=None)
@given(random_dag())
def test_bom_explode_equals_path_enumeration(dag):
    import pandas as pd

    nodes, edges = dag
    bom = pd.DataFrame(edges, columns=["parent_sku", "child_sku", "qty_per"])
    children = bom_children(bom)
    assert bom_explode(nodes[0], children) == pytest.approx(_paths_total(nodes[0], edges))
