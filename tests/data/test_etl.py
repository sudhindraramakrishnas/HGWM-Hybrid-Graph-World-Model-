"""Transactional data -> weekly node panels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def test_panel_has_one_row_per_node_week(panels, graph, dataset):
    n_weeks = len(dataset.weeks)
    for node_type, panel in panels.by_type.items():
        assert len(panel) == n_weeks * len(graph.node_ids[node_type])
        assert not panel.duplicated(["week", "node_id"]).any()


def test_panels_have_no_missing_values(panels):
    for node_type, panel in panels.by_type.items():
        assert not panel.isna().any().any(), node_type
    assert not panels.global_.isna().any().any()


def test_ns_state_matches_inventory(panels, dataset):
    ns = panels.by_type["ns"].set_index(["week", "node_id"])
    inv = dataset.table("tx_inventory")
    row = inv[(inv.week == 50) & (inv.sku == "A")].iloc[0]
    assert ns.loc[(50, "ns_A"), "on_hand"] == row.on_hand
    assert ns.loc[(50, "ns_A"), "backlog"] == row.backlog


def test_pipeline_buckets_sum_to_open_qty(panels):
    ns = panels.by_type["ns"]
    bucket_cols = [c for c in ns.columns if c.startswith("pipe_k")]
    assert bucket_cols, "expected pipeline bucket columns"
    np.testing.assert_allclose(ns[bucket_cols].sum(axis=1), ns["pipeline_open_qty"])


def test_open_po_at_placement_sits_in_last_bucket(panels, dataset):
    po = dataset.table("tx_purchase_orders")
    first = po[po.sku == "D"].sort_values("week_placed").iloc[0]
    k = int(first.promised_week - first.week_placed)
    ns = panels.by_type["ns"].set_index(["week", "node_id"])
    assert ns.loc[(int(first.week_placed), "ns_D"), f"pipe_k{k}"] >= first.qty_ordered


def test_res_capacity_features(panels):
    res = panels.by_type["res"]
    np.testing.assert_allclose(res["remaining_capacity"], res["available_capacity"] - res["used"])
    assert res["utilization"].between(0, 1.0 + 1e-9).all()


def test_supplier_trailing_features_in_range(panels):
    sup = panels.by_type["sup"]
    assert sup["fill_rate_trailing"].between(0, 1).all()
    assert (sup["lt_realised_trailing"] > 0).all()
    s4 = sup[sup.node_id == "sup_S4"].set_index("week")
    # S4 availability drops to 0.55 in weeks 60-70 (planted event)
    assert s4.loc[65, "availability"] == 0.55


def test_global_panel(panels, dataset):
    g = panels.global_
    assert len(g) == len(dataset.weeks)
    assert {"price_steel", "price_copper", "freight_index", "fuel_index"} <= set(g.columns)


def test_multihop_dynamic_features(panels):
    ns = panels.by_type["ns"].set_index(["week", "node_id"])
    week = 100
    fa = ns.loc[(week, "ns_A"), "forecast"]
    fb = ns.loc[(week, "ns_B"), "forecast"]
    assert ns.loc[(week, "ns_G"), "exploded_requirement"] == 3 * (fa + fb)
    assert (panels.by_type["ns"]["cover_weeks"] >= 0).all()


def test_reconciliation_report_shape(panels):
    rep = panels.reconciliation
    assert {"check", "key", "expected", "actual"} <= set(rep.columns)
    assert isinstance(rep, pd.DataFrame)
