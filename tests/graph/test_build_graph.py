"""Static graph built from master data (Phase 1 acceptance)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hgwm.graph.build_graph import (
    BomCycleError,
    bom_levels,
    compare_with_gnn_edges,
)


def test_node_counts_by_type(graph):
    assert {t: len(ids) for t, ids in graph.node_ids.items()} == {
        "ns": 7, "res": 2, "sup": 3, "dem": 2,
    }


def test_node_ids_sorted_and_indexed(graph):
    for node_type, ids in graph.node_ids.items():
        assert list(ids) == sorted(ids)
        assert all(graph.node_index[node_type][nid] == i for i, nid in enumerate(ids))


def test_edge_counts_by_relation(graph):
    assert {r: len(e.src) for r, e in graph.edges.items()} == {
        "component_of": 10, "consumes": 4, "supplies": 3, "serves": 2,
    }


def test_edges_sorted_by_destination(graph):
    for edge in graph.edges.values():
        assert np.all(np.diff(edge.dst) >= 0)


def test_edge_indices_in_range(graph):
    for edge in graph.edges.values():
        assert edge.src.min() >= 0 and edge.src.max() < len(graph.node_ids[edge.src_type])
        assert edge.dst.min() >= 0 and edge.dst.max() < len(graph.node_ids[edge.dst_type])


def test_component_of_carries_qty_per(graph):
    edge = graph.edges["component_of"]
    pairs = {
        (graph.node_ids["ns"][s], graph.node_ids["ns"][d]): q
        for s, d, q in zip(edge.src, edge.dst, edge.attr)
    }
    assert pairs[("ns_G", "ns_C")] == 2
    assert pairs[("ns_G", "ns_F")] == 1


def test_derived_edges_match_gnn_edges_file(graph, dataset):
    report = compare_with_gnn_edges(graph, dataset.table("gnn_edges"))
    assert report.empty, report.to_string()


def test_bom_levels(graph):
    assert graph.bom_level == {"A": 0, "B": 0, "C": 1, "D": 1, "E": 1, "F": 1, "G": 2}


def test_bom_cycle_is_rejected():
    bom = pd.DataFrame(
        {"parent_sku": ["X", "Y"], "child_sku": ["Y", "X"], "qty_per": [1, 1]}
    )
    with pytest.raises(BomCycleError):
        bom_levels(["X", "Y"], bom)
