"""Phase 6F: rich state, week conditions, the world encoder (stages 1-3), emphasis and save / load."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hgwm.data import feature_roles as fr
from hgwm.data.feature_roles import GLOBAL
from hgwm.encoder.dataset import build_graph_bank
from hgwm.encoder.normalize import fit_scaler
from hgwm.encoder.rich_state import HISTORY, RICH_COLUMNS, with_rich_state
from hgwm.encoder.world import PHYSICS, PHYSICS_CAP, MultiAggLayer, WorldConfig, build_world_model, edge_weights
from hgwm.graph.schema import NS, RES, SUP
from hgwm.operators.conditions import (
    AUX_COLUMNS,
    COND_COLUMNS,
    ConditionScaler,
    attach_world,
    build_conditions,
    physics_bank,
)
from hgwm.operators.features import OperatorContext
from hgwm.operators.history import operator_tables
from hgwm.operators.known import KnownTables
from hgwm.transition.network import build_wm_network
from hgwm.operators.model import load_operator_model, save_operator_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def rich(seed_tensors, seed_ds, schema):
    return with_rich_state(seed_tensors, seed_ds, schema)


@pytest.fixture(scope="module")
def alloc_table(seed_tensors, seed_triples, seed_ds, seed_graph, schema, split_cfg):
    net = build_wm_network(seed_graph)
    ctx = OperatorContext.build(net, seed_ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())
    t = operator_tables(seed_tensors, seed_triples, ctx, schema, KnownTables.from_dataset(seed_ds), split_cfg)
    return t.allocation.assign(dataset="seed_0"), net


@pytest.fixture(scope="module")
def world(rich, seed_ds, schema, alloc_table):
    arrays = build_conditions(seed_ds, rich, schema)
    scaler = fit_scaler(rich, (1, 181))
    mask = (np.asarray(rich.weeks) >= 1) & (np.asarray(rich.weeks) <= 181)
    cs = ConditionScaler.fit([arrays], [mask])
    bank = attach_world(build_graph_bank({"seed_0": rich}, scaler), {"seed_0": arrays}, cs,
                        lambda x: scaler.transform(GLOBAL, x), rich.edge_attr)
    table, net = alloc_table
    return arrays, physics_bank(table, bank, net), cs


def _col(t, node_type, name, week, key):
    i = list(t.node_ids[node_type]).index(key)
    return float(t.x[node_type][list(t.weeks).index(week)][i][t.feature_names[node_type].index(name)])


# --------------------------------------------------------------------------- rich state (6F.1)

def test_rich_columns_have_roles_and_never_look_ahead(rich):
    for t, cols in RICH_COLUMNS.items():
        assert rich.feature_names[t][-len(cols):] == cols
        for c in cols:
            assert fr.timing(t, c) == fr.CLOSE, (t, c)          # all known at the close of the week
        assert np.isfinite(np.asarray(rich.x[t])).all()


def test_rich_values_equal_the_tables(rich, seed_ds):
    sp = seed_ds.table("tx_supply_plan")
    r = sp[(sp["week_made"] == 100) & (sp["sku"] == "A") & (sp["lag"] == 2)].iloc[0]
    assert _col(rich, NS, "por_start_l2", 100, "ns_A") == pytest.approx(r["planned_start"])
    assert _col(rich, NS, "por_req_l2", 100, "ns_A") == pytest.approx(r["requirement"])
    dem = seed_ds.table("tx_demand").set_index(["week", "sku"])["actual"]
    for j in range(1, HISTORY + 1):
        assert _col(rich, NS, f"hist_use_l{j}", 100, "ns_A") == dem[(100 - j + 1, "A")]
    assert _col(rich, NS, "hist_use_l3", 2, "ns_A") == 0                        # before week 1
    bl = seed_ds.table("tx_backlog").set_index(["week", "sku"])
    assert _col(rich, NS, "backlog_due", 150, "ns_B") == bl.loc[(150, "B"), "open_due"]


def test_history_shifts_one_week_per_week(rich):
    a = [_col(rich, RES, f"hist_util_l{j}", 120, "res_Line1") for j in range(1, HISTORY + 1)]
    b = [_col(rich, RES, f"hist_util_l{j}", 121, "res_Line1") for j in range(1, HISTORY + 1)]
    assert a[:-1] == pytest.approx(b[1:])


# --------------------------------------------------------------------------- conditions (6F.2)

def test_conditions_are_next_week(world, seed_ds, rich):
    arrays, _, _ = world
    alloc = seed_ds.table("tx_allocation").set_index(["week", "sku"])["requested"]
    i = list(rich.node_ids[NS]).index("ns_A")
    w = list(rich.weeks).index(99)
    assert arrays.cond[NS][w, i, COND_COLUMNS[NS].index("plan")] == alloc[(100, "A")]
    assert arrays.cond_global[w] == pytest.approx(np.asarray(rich.global_x)[w + 1])
    assert np.isnan(arrays.aux[NS][-1]).all()                                   # no week after the last
    led = seed_ds.table("tx_ledger").set_index(["week", "sku"])["closing"]
    assert arrays.aux[NS][w, i, AUX_COLUMNS[NS].index("on_hand")] == led[(100, "A")]


def test_condition_scaler_round_trip(world, tmp_path):
    _, _, cs = world
    cs.save(tmp_path / "c.json")
    again = ConditionScaler.load(tmp_path / "c.json")
    x = np.random.default_rng(0).uniform(0, 500, (3, 7, 3))
    np.testing.assert_allclose(again.cond(NS, x), cs.cond(NS, x))


# --------------------------------------------------------------------------- the model (6F.3)

def test_multi_aggregation_sums_with_bom_weights():
    layer = MultiAggLayer([NS], [(NS, "has_component", NS)], 2, 0.0)
    for p in layer.parameters():
        torch.nn.init.zeros_(p)
    layer.norm[NS] = torch.nn.Identity()                  # look at the aggregate itself (LayerNorm is scale-free)
    with torch.no_grad():
        layer.rel["ns__has_component__ns"].weight.copy_(torch.eye(2))
        layer.combine["ns__has_component__ns"].weight[:, :2] = torch.eye(2)       # read only the weighted sum
    h = {NS: torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])}
    edges = {(NS, "has_component", NS): torch.tensor([[0, 0], [1, 2]])}
    w1 = layer(h, edges, {(NS, "has_component", NS): torch.tensor([1.0, 1.0])})
    w3 = layer(h, edges, {(NS, "has_component", NS): torch.tensor([1.0, 3.0])})
    assert not torch.allclose(w1[NS][2], w3[NS][2]) and torch.allclose(w1[NS][1], w3[NS][1])
    assert edge_weights({"e": np.array([2.0, 4.0])})["e"].tolist() == [0.5, 1.0]


def test_world_model_shapes_gradients_and_plan_sensitivity(world, rich):
    _, bank, _ = world
    torch.manual_seed(0)
    first = rich
    model = build_world_model({t: len(n) for t, n in first.feature_names.items()},
                              {t: len(n) for t, n in first.node_ids.items()}, list(first.edge_index),
                              len(first.global_feature_names), {t: len(c) for t, c in COND_COLUMNS.items()},
                              WorldConfig(hidden=8, layers=2, cond_layers=1, dropout=0.0))
    rows = torch.tensor([10, 50, 99])
    out = model.encode(bank, rows)
    assert out.shape == (3, len(first.node_ids[NS]), 2 * 8 + len(PHYSICS))   # h (item + line/supplier) + arithmetic
    assert isinstance(model.heads.allocation.net[1], torch.nn.GELU)
    torch.testing.assert_close(out[..., -len(PHYSICS):], bank.phys[rows])         # the fixed layer, passed through
    loss = out.pow(2).mean() + model.aux_loss(bank)
    loss.backward()
    assert all(p.grad is not None for p in model.memory.parameters())
    assert model.memory.identity[NS].grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        base = model.encode(bank, rows)
        bumped = dict(bank.cond)
        bumped[NS] = bank.cond[NS].clone()
        bumped[NS][:, 0, 0] += 3.0                       # change one item's plan
        from dataclasses import replace
        moved = model.encode(replace(bank, cond=bumped), rows)
    assert not torch.allclose(base[:, 1:], moved[:, 1:])            # the change reaches other items


def test_save_and_load_world_model(world, rich, tmp_path):
    _, bank, _ = world
    spec = {"kind": "world", "in_dims": {t: len(n) for t, n in rich.feature_names.items()},
            "n_nodes": {t: len(n) for t, n in rich.node_ids.items()},
            "edge_types": [list(e) for e in rich.edge_index], "global_dim": len(rich.global_feature_names),
            "cond_dims": {t: len(c) for t, c in COND_COLUMNS.items()},
            "world": WorldConfig(hidden=8, layers=1, cond_layers=1).to_dict()}
    model = build_world_model(spec["in_dims"], spec["n_nodes"], [tuple(e) for e in spec["edge_types"]],
                              spec["global_dim"], spec["cond_dims"], WorldConfig(**spec["world"])).eval()
    save_operator_model(model, tmp_path, spec)
    again, meta = load_operator_model(tmp_path)
    rows = torch.tensor([5, 6])
    with torch.no_grad():
        torch.testing.assert_close(model.encode(bank, rows), again.encode(bank, rows))
    assert meta["kind"] == "world"


# --------------------------------------------------------------------------- emphasis (D2)

def test_emphasis_weights_rationed_rows_and_late_orders():
    from hgwm.operators.train import EMPHASIS, _emphasis
    df = pd.DataFrame({"granted_share": [1.0, 0.5, 1.0], "proportional_share": [1.0, 1.0, 0.7]})
    assert _emphasis(df).tolist() == [1.0, EMPHASIS["rationed"], EMPHASIS["rationed"]]
    assert _emphasis(pd.DataFrame({"delay": [0, 1, -1]})).tolist() == [1.0, EMPHASIS["late"], 1.0]


def test_physics_layer_equals_model_a_inputs(world, alloc_table):
    """The fixed arithmetic in the bank is exactly the allocation table's rule values (covers capped)."""
    _, bank, _ = world
    table, net = alloc_table
    r = table[(table["week"] == 120)].iloc[0]
    got = bank.phys[bank.row(0, 119), list(net.skus).index(r["sku"])]
    want = np.clip(r[list(PHYSICS)].to_numpy(float), 0, PHYSICS_CAP)
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-6)
    bought = [i for i, s in enumerate(net.skus) if not bool(net.is_make[i])]
    assert float(bank.phys[:, bought].abs().sum()) == 0
