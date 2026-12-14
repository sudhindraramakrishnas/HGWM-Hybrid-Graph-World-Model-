"""Panels + static graph -> per-week tensors."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from hgwm.graph.snapshots import (
    build_graph_tensors,
    load_graph_tensors,
    save_graph_tensors,
    to_hetero_data,
    week_snapshot,
)


@pytest.fixture(scope="module")
def tensors(graph, panels, schema):
    return build_graph_tensors(graph, panels, schema)


def test_feature_tensor_shapes(tensors, graph, dataset):
    n_weeks = len(dataset.weeks)
    for node_type, x in tensors.x.items():
        assert x.shape[:2] == (n_weeks, len(graph.node_ids[node_type]))
        assert x.shape[2] == len(tensors.feature_names[node_type])
        assert x.dtype == np.float32
        assert np.isfinite(x).all()


def test_reverse_relations_added(tensors):
    keys = set(tensors.edge_index)
    assert ("ns", "component_of", "ns") in keys
    assert ("ns", "has_component", "ns") in keys
    assert ("ns", "supplied_by", "sup") in keys
    fwd = tensors.edge_index[("sup", "supplies", "ns")]
    rev = tensors.edge_index[("ns", "supplied_by", "sup")]
    assert np.array_equal(fwd[::-1], rev)


def test_week_snapshot_values(tensors, panels):
    snap = week_snapshot(tensors, 50)
    names = list(tensors.feature_names["ns"])
    col = names.index("on_hand")
    row = list(tensors.node_ids["ns"]).index("ns_A")
    ns = panels.by_type["ns"].set_index(["week", "node_id"])
    assert snap["x"]["ns"][row, col] == ns.loc[(50, "ns_A"), "on_hand"]


def test_unknown_week_raises(tensors):
    with pytest.raises(KeyError):
        week_snapshot(tensors, 9999)


def test_save_load_roundtrip(tensors, tmp_path):
    save_graph_tensors(tensors, tmp_path)
    loaded = load_graph_tensors(tmp_path)
    for t in tensors.x:
        np.testing.assert_array_equal(loaded.x[t], tensors.x[t])
    for k in tensors.edge_index:
        np.testing.assert_array_equal(loaded.edge_index[k], tensors.edge_index[k])
    assert loaded.feature_names == tensors.feature_names


@pytest.mark.skipif(importlib.util.find_spec("torch_geometric") is None,
                    reason="torch_geometric not installed")
def test_to_hetero_data(tensors):
    data = to_hetero_data(tensors, 50)
    assert data["ns"].x.shape[0] == 7
    assert data["ns", "component_of", "ns"].edge_index.shape[1] == 10


def test_to_hetero_data_without_pyg_gives_clear_error(tensors):
    if importlib.util.find_spec("torch_geometric") is not None:
        pytest.skip("torch_geometric installed")
    with pytest.raises(ImportError, match="torch_geometric"):
        to_hetero_data(tensors, 50)
