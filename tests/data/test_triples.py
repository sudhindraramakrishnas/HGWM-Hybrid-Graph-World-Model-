"""Training triples: timing / leakage, label consistency, counts, persistence."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from hgwm.data import feature_roles as fr
from hgwm.data.labels import lead_time_labels, production_labels
from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.data.triples import (ACTIONS, EXPEDITE_QTY, ORDER_QTY, PRODUCTION_PLAN, action_matrix,
                               build_triples, example_inputs, load_triples, save_triples)


def test_one_example_per_week_after_the_first(seed_triples, seed_ds):
    assert seed_triples.example_weeks == tuple(range(2, seed_ds.weeks[-1] + 1))
    assert len(seed_triples.example_weeks) == 259


def test_every_example_has_all_labels(seed_triples, seed_ds):
    weeks = set(seed_triples.example_weeks)
    n_skus, n_made = len(seed_ds.table("mdm_skus")), 4
    assert set(seed_triples.labels_production["week"]) == weeks
    assert len(seed_triples.labels_production) == len(weeks) * n_made
    assert len(seed_triples.next_state) == len(seed_triples.bookkeeping) == len(weeks) * n_skus
    assert len(seed_triples.capacity) == len(weeks) * 2
    lt = seed_triples.labels_lead_time
    assert len(lt) > 150 and lt["week_placed"].between(2, 260).all()
    assert (~lt["censored"]).sum() > 0.95 * len(lt)


def _corrupt_from(tensors, week):
    """Tensors with every week-`week` value that is not start-known (and all later weeks) garbled."""
    pos = tensors.week_position(week)
    x = {}
    for node_type, arr in tensors.x.items():
        new = arr.copy()
        names = tensors.feature_names[node_type]
        hidden = [i for i, c in enumerate(names) if fr.timing(node_type, c) == fr.CLOSE]
        new[pos][:, hidden] = -999.0
        new[pos + 1:] = -999.0
        x[node_type] = new
    g = tensors.global_x.copy()
    g[pos + 1:] = -999.0
    return replace(tensors, x=MappingProxyType(x), global_x=g)


@pytest.mark.parametrize("week", [2, 57, 140, 260])
def test_inputs_do_not_see_what_week_k_realised(seed_tensors, seed_triples, week):
    clean = example_inputs(seed_tensors, seed_triples, week)
    dirty = example_inputs(_corrupt_from(seed_tensors, week), seed_triples, week)
    for key in ("state", "exogenous"):
        for t in clean[key]:
            np.testing.assert_array_equal(clean[key][t], dirty[key][t])
    np.testing.assert_array_equal(clean["exogenous_global"], dirty["exogenous_global"])
    np.testing.assert_array_equal(clean["actions"], dirty["actions"])


def test_state_input_is_close_of_previous_week(seed_tensors, seed_triples):
    inp = example_inputs(seed_tensors, seed_triples, 100)
    np.testing.assert_array_equal(inp["state"]["ns"], seed_tensors.x["ns"][seed_tensors.week_position(99)])
    with pytest.raises(KeyError):
        example_inputs(seed_tensors, seed_triples, 1)


def test_production_labels_consistent(seed_triples):
    p = seed_triples.labels_production
    assert (p["allocated"] <= p["requested"]).all()
    assert (p["started"] <= p["allocated"]).all()
    assert (p["good"] <= p["started"]).all()
    y = p["yield_label"].dropna()
    assert y.between(0.5, 1.0).all()
    assert (p["rationed"] == (p["limiting_material"] != "")).all()
    assert p["rationed"].sum() > 30


def test_lead_time_labels_consistent(seed_triples, seed_ds):
    lt = seed_triples.labels_lead_time
    done = lt[~lt["censored"]]
    assert (done["lead_time_wk"] >= 1).all()
    assert (done["fill_ratio"] <= 1.0).all()
    assert lt["po_id"].is_unique
    assert (lt.loc[lt["expedited"], "weeks_saved"] >= 1).all()
    ex = seed_ds.table("tx_expedites")
    placed_in_examples = ex["po_id"].isin(lt["po_id"])          # opening orders are not examples
    assert lt["expedited"].sum() == placed_in_examples.sum() > 0
    assert set(lt.loc[lt["expedited"], "po_id"]) == set(ex.loc[placed_in_examples, "po_id"])
    assert (lt["quoted_lt_wk"] >= 1).all()


def test_actions_match_transactions(seed_triples, seed_ds, seed_tensors):
    a = seed_triples.actions
    po = seed_ds.table("tx_purchase_orders")
    orders = a[a["action"] == ORDER_QTY].groupby("week")["value"].sum()
    raw = po[po["week_placed"] >= 2].groupby("week_placed")["qty_ordered"].sum()
    pd.testing.assert_series_equal(orders[orders > 0], raw.rename_axis("week").rename("value").astype(float))
    values, mask = action_matrix(seed_triples, seed_tensors.node_ids["ns"], 100)
    by_sku = dict(zip([n[3:] for n in seed_tensors.node_ids["ns"]], mask))
    assert by_sku["A"].tolist() == [True, False, False]                  # made: plan only
    assert by_sku["D"].tolist() == [False, True, True]                   # bought: order + expedite
    assert ACTIONS == (PRODUCTION_PLAN, ORDER_QTY, EXPEDITE_QTY)
    assert values.shape == (7, 3)


def test_bookkeeping_closes_to_next_state(seed_triples):
    merged = seed_triples.bookkeeping.merge(seed_triples.next_state, on=["week", "node_id"])
    np.testing.assert_allclose(merged["closing"], merged["on_hand"])


def test_save_and_load_round_trip(seed_triples, tmp_path):
    save_triples(seed_triples, tmp_path, extra={"dataset": "seed_0"})
    back = load_triples(tmp_path)
    assert back.example_weeks == seed_triples.example_weeks
    assert dict(back.exogenous_columns) == dict(seed_triples.exogenous_columns)
    for name, df in seed_triples.tables().items():
        pd.testing.assert_frame_equal(back.tables()[name], df, check_dtype=False)
    with pytest.raises(FileNotFoundError):
        load_triples(tmp_path / "missing")


def _with_table(ds, name, df):
    return PilotDataset(root=ds.root, tables=MappingProxyType({**ds.tables, name: df}))


def test_inconsistent_production_labels_raise(seed_ds, seed_graph, schema):
    alloc = seed_ds.table("tx_allocation").copy()
    alloc.loc[alloc.index[10], "started"] = alloc.loc[alloc.index[10], "allocated"] + 5
    with pytest.raises(DatasetError, match="started > allocated"):
        production_labels(_with_table(seed_ds, "tx_allocation", alloc), seed_graph, schema)


def test_triples_need_v2_tables(dataset, graph, schema, panels):
    from hgwm.graph.snapshots import build_graph_tensors

    tensors = build_graph_tensors(graph, panels, schema)
    with pytest.raises(DatasetError, match="tx_allocation"):
        build_triples(dataset, graph, schema, tensors)


def test_lead_time_labels_on_pilot_data_without_po_numbers(dataset, schema):
    lt = lead_time_labels(dataset, schema)
    assert lt["po_id"].is_unique and not lt["expedited"].any()
