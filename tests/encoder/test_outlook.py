"""Phase 6G: outlook targets and rules, the extra history inputs, the outlook heads and their bank."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from hgwm.data import feature_roles as fr
from hgwm.data.feature_roles import GLOBAL
from hgwm.encoder.dataset import build_graph_bank
from hgwm.encoder.normalize import fit_scaler
from hgwm.encoder.outlook_heads import (
    OutlookHeads,
    column_loss,
    outlook_bank,
    predict_outlook,
    rule_output,
)
from hgwm.encoder.outlook_state import (
    OUTLOOK_COLUMNS,
    history_columns,
    with_outlook_state,
)
from hgwm.encoder.rich_state import with_rich_state
from hgwm.encoder.world import WorldConfig, build_world_model
from hgwm.graph.schema import NS, RES, SUP
from hgwm.operators.conditions import (
    COND_COLUMNS,
    ConditionScaler,
    attach_world,
    build_conditions,
)
from hgwm.operators.outlook import (
    OUTLOOK,
    OUTLOOK_TYPES,
    _back,
    build_outlook,
    columns,
    horizon_mask,
    width,
)

W = 100           # state week used for hand checks (k = 101..104)


@pytest.fixture(scope="module")
def keys(seed_tensors, schema):
    return {t: [n[len(schema.node_types[t].id_prefix):] for n in seed_tensors.node_ids[t]] for t in OUTLOOK_TYPES}


@pytest.fixture(scope="module")
def arrays(seed_ds, seed_tensors, keys):
    return build_outlook(seed_ds, seed_tensors.weeks, keys)


def _cell(arr, weeks, t, keys, key, col, week=W):
    return float(arr[t][list(weeks).index(week), keys[t].index(key), [c.name for c in columns(t)].index(col)])


# --------------------------------------------------------------------------- targets and rules (6G.1)

def test_shapes_and_columns(arrays, seed_tensors, keys):
    assert {c.group for c in OUTLOOK} == {"G1", "G3", "G4", "G5", "G6", "G7"}       # G2 = G1 on episode weeks
    for t in OUTLOOK_TYPES:
        shape = (len(seed_tensors.weeks), len(keys[t]), len(columns(t)))
        assert arrays.target[t].shape == shape and arrays.base[t].shape == shape


def test_supplier_late_share_is_a_hand_count(arrays, seed_ds, seed_tensors, keys):
    po, gr = seed_ds.table("tx_purchase_orders"), seed_ds.table("tx_goods_receipts")
    sup = keys[SUP][0]
    due = po[(po["supplier"] == sup) & po["promised_week"].between(W + 1, W + 4)]
    actual = due["po_id"].map(gr.set_index("po_id")["actual_week"])
    want = float((actual.isna() | (actual > due["promised_week"])).mean())
    assert _cell(arrays.target, seed_tensors.weeks, SUP, keys, sup, "late_share") == pytest.approx(want)
    past = gr[(gr["supplier"] == sup) & gr["actual_week"].between(W - 12, W)]                # the rule: up to w
    rule = float((past["actual_week"] > past["promised_week"]).mean())
    assert _cell(arrays.base, seed_tensors.weeks, SUP, keys, sup, "late_share") == pytest.approx(rule)


def test_demand_target_uses_the_forecast_published_at_w(arrays, seed_ds, seed_tensors, keys):
    pump = next(k for k in keys[NS] if seed_ds.table("mdm_skus").set_index("sku").at[k, "type"] == "finished")
    fs = seed_ds.table("tx_forecast_snapshots")
    f = fs[(fs["week_made"] == W) & (fs["sku"] == pump) & (fs["lag"] == 1)]["forecast"].iloc[0]
    dem = seed_ds.table("tx_demand").set_index(["week", "sku"])["actual"]
    want = np.log((dem[(W + 1, pump)] + 1) / (f + 1))
    assert _cell(arrays.target, seed_tensors.weeks, NS, keys, pump, "dem_l1") == pytest.approx(want)
    bought = next(k for k in keys[NS] if seed_ds.table("mdm_skus").set_index("sku").at[k, "make_or_buy"] == "buy")
    assert np.isnan(_cell(arrays.target, seed_tensors.weeks, NS, keys, bought, "dem_l1"))          # pumps only


def test_sop_flags_follow_the_next_cycle(arrays, seed_ds, seed_tensors, keys):
    cycles = np.sort(seed_ds.table("tx_sop_cycles")["cycle_week"].unique())
    dec = seed_ds.table("tx_sop_decisions")
    line_col = [c.name for c in columns(RES)].index("sop_overtime")
    weeks = list(seed_tensors.weeks)
    for w in range(60, 140):
        nxt = cycles[cycles >= w + 1]
        for j, line in enumerate(keys[RES]):
            got = arrays.target[RES][weeks.index(w), j, line_col]
            if len(nxt) == 0 or nxt[0] > w + 4:
                assert np.isnan(got)
            else:
                want = ((dec["cycle_week"] == nxt[0]) & (dec["lever"] == "overtime") & (dec["target"] == line)).any()
                assert got == float(want)


def test_trailing_sums_never_read_ahead():
    g = np.arange(40, dtype=float).reshape(20, 2)
    weeks = np.array([5, 10])
    before = _back(g, weeks, n=3)
    g2 = g.copy()
    g2[10:] = 1e6                                     # weeks 11.. changed
    np.testing.assert_array_equal(_back(g2, weeks, n=3), before)
    np.testing.assert_array_equal(before[1], g[7:10].sum(0))     # weeks 8..10


def test_horizon_mask_keeps_windows_inside_their_split():
    w = np.array([0, 1, 178, 179, 182, 217, 218, 230])
    np.testing.assert_array_equal(horizon_mask(w), [False, True, True, False, True, True, False, False])


# --------------------------------------------------------------------------- history inputs (6G.2)

@pytest.fixture(scope="module")
def rich(seed_tensors, seed_ds, schema):
    return with_outlook_state(with_rich_state(seed_tensors, seed_ds, schema), seed_ds, schema)


def test_outlook_inputs_have_roles_and_values(rich, seed_ds):
    for t, cols in OUTLOOK_COLUMNS.items():
        assert rich.feature_names[t][-len(cols):] == cols
        assert all(fr.timing(t, c) == fr.CLOSE for c in cols)
        assert np.isfinite(np.asarray(rich.x[t])).all()
    gr = seed_ds.table("tx_goods_receipts")
    sup = rich.node_ids[SUP][0]
    got = gr[(gr["supplier"] == sup.split("_", 1)[1]) & (gr["week_received"] == W)]
    want = float((got["actual_week"] - got["promised_week"]).mean()) if len(got) else 0.0
    i = list(rich.weeks).index(W)
    j = rich.feature_names[SUP].index("hist_delay_l1")
    assert float(rich.x[SUP][i][0][j]) == pytest.approx(want, abs=1e-5)
    q = rich.feature_names[NS].index("weeks_to_qend")
    assert 0 <= float(rich.x[NS][i][0][q]) <= 13


def test_history_columns_cover_hist_and_extras(rich):
    pos = history_columns(dict(rich.feature_names), extra={SUP: ("otif_4w",)})
    names = rich.feature_names
    assert all(names[NS][i].startswith("hist_") for i in pos[NS]) and pos[NS]
    assert "por_start_l1" not in [names[NS][i] for i in pos[NS]]


# --------------------------------------------------------------------------- heads and bank (6G.3)

@pytest.fixture(scope="module")
def bank(rich, seed_ds, schema, keys):
    arrays = build_conditions(seed_ds, rich, schema)
    scaler = fit_scaler(rich, (1, 181))
    mask = (np.asarray(rich.weeks) >= 1) & (np.asarray(rich.weeks) <= 181)
    cs = ConditionScaler.fit([arrays], [mask])
    b = attach_world(build_graph_bank({"seed_0": rich}, scaler), {"seed_0": arrays}, cs,
                     lambda x: scaler.transform(GLOBAL, x), rich.edge_attr)
    b = b.__class__(**{**b.__dict__, "phys": torch.zeros(b.n_graphs, len(keys[NS]), 4)})
    return outlook_bank(b, {"seed_0": build_outlook(seed_ds, rich.weeks, keys)}, ["seed_0"])


def test_rule_scores_one_on_training_rows(bank):
    ob = bank.outlook
    for t in OUTLOOK_TYPES:
        for j, col in enumerate(columns(t)):
            y = ob.target[t][ob.train_rows][..., j].reshape(-1)
            ok = torch.isfinite(y)
            if not ok.any():
                continue
            base = ob.base[t][ob.train_rows][..., j].reshape(-1)[ok]
            assert torch.isfinite(base).all()                                 # missing rules filled
            rel = float(column_loss(col, rule_output(col, base, ob.spread), y[ok])) / ob.norm[col.name]
            assert rel == pytest.approx(1.0, rel=1e-4), col.name
    weeks = np.asarray(bank.weeks)
    assert torch.isnan(ob.target[NS][int(np.flatnonzero(weeks == 180)[0])]).all()   # 181..184 crosses 182


def test_world_model_with_outlook_and_supplier_attention(bank, rich):
    cfg = WorldConfig(hidden=8, layers=1, cond_layers=1, head_hidden=8, outlook=True, supplier_attention=True)
    model = build_world_model({t: len(n) for t, n in rich.feature_names.items()},
                              {t: len(n) for t, n in rich.node_ids.items()}, list(rich.edge_index),
                              len(rich.global_feature_names), {t: len(c) for t, c in COND_COLUMNS.items()}, cfg)
    rows = torch.tensor([50, 51, 52])
    model.train()
    model.encode(bank, rows)
    outs = model.outlook_outputs()
    for c in OUTLOOK:
        assert outs[c.name].shape == (3 * len(rich.node_ids[c.node_type]), width(c))
    loss = model.outlook_loss(bank)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.sup_attention.attn.in_proj_weight.grad.abs().sum() > 0     # suppliers see each other
    assert model.sup_attention.last_weights.shape[-1] == len(rich.node_ids[SUP])
    pred = predict_outlook(model, bank, [50, 51])
    assert pred["late_share"].shape == (2, len(rich.node_ids[SUP]), 1)
    assert pred["dem_l1"].shape == (2, len(rich.node_ids[NS]), 3)


def test_heads_group_by_operator():
    heads = OutlookHeads({NS: 6, RES: 4, SUP: 4}, hidden=5, dropout=0.0)
    assert sorted(heads.heads) == sorted(f"{g}_{t}" for g, t in {(c.group, c.node_type) for c in OUTLOOK})
    out = heads({NS: torch.rand(7, 6), RES: torch.rand(2, 4), SUP: torch.rand(3, 4)})
    assert out["attain"].shape == (7, 1) and out["line_attain"].shape == (2, 1) and out["delay"].shape == (3, 1)


# --------------------------------------------------------------------------- compact history (6G.6)

@pytest.fixture(scope="module")
def compact(seed_tensors, seed_ds, schema):
    from hgwm.encoder.history_summary import compact_history
    return compact_history(seed_tensors, seed_ds, schema)


def test_compact_history_replaces_item_and_line_lags(compact):
    from hgwm.encoder.history_summary import SUMMARY_COLUMNS
    for t, cols in SUMMARY_COLUMNS.items():
        names = compact.feature_names[t]
        assert names[-len(cols):] == cols
        assert all(fr.timing(t, c) == fr.CLOSE for c in cols)
        assert np.isfinite(np.asarray(compact.x[t])).all()
    assert not any(c.startswith("hist_") for c in compact.feature_names[NS])
    assert not any(c.startswith("hist_") for c in compact.feature_names[RES])
    assert any(c.startswith("hist_") for c in compact.feature_names[SUP])          # suppliers keep their lags


def test_compact_summaries_equal_the_tables(compact, seed_ds, keys):
    gr = seed_ds.table("tx_goods_receipts")
    sup = keys[SUP][0]
    win = gr[(gr["supplier"] == sup) & gr["week_received"].between(W - 3, W)]
    want = float((win["actual_week"] > win["promised_week"]).mean()) if len(win) else 0.0
    i = list(compact.weeks).index(W)
    j = compact.feature_names[SUP].index("sum_late_4w")
    assert float(compact.x[SUP][i][0][j]) == pytest.approx(want, abs=1e-5)
    dem = seed_ds.table("tx_demand")
    pump = next(k for k in keys[NS] if seed_ds.table("mdm_skus").set_index("sku").at[k, "type"] == "finished")
    d = dem[(dem["sku"] == pump) & dem["week"].between(W - 12, W)]
    want = np.log((d["actual"].sum() + 1) / (d["forecast"].sum() + 1))
    j = compact.feature_names[NS].index("sum_fbias_13w")
    assert float(compact.x[NS][i][keys[NS].index(pump)][j]) == pytest.approx(want, abs=1e-4)


def test_summaries_never_read_ahead(seed_tensors, seed_ds, schema):
    from dataclasses import replace as _replace

    from hgwm.encoder.history_summary import compact_history
    cut = W
    tables = {k: v for k, v in seed_ds.tables.items()}
    for name, col in (("tx_goods_receipts", "week_received"), ("tx_demand", "week"), ("tx_ledger", "week"),
                      ("tx_backlog", "week"), ("tx_capacity", "week"), ("tx_allocation", "week")):
        df = tables[name]
        tables[name] = df.assign(**{c: df[c].where(df[col] <= cut, 0) for c in df.columns
                                    if c not in (col, "sku", "supplier", "line", "po_id", "new_disposition",
                                                 "limiting_material", "promised_week", "actual_week")})
    a = compact_history(seed_tensors, seed_ds, schema)
    b = compact_history(seed_tensors, _replace(seed_ds, tables=tables), schema)
    i = list(a.weeks).index(cut)
    for t in (NS, RES, SUP):
        cols = [k for k, c in enumerate(a.feature_names[t]) if c.startswith("sum_")]
        np.testing.assert_allclose(np.asarray(a.x[t])[i][:, cols], np.asarray(b.x[t])[i][:, cols], atol=1e-6)


# --------------------------------------------------------------------------- pre-training (6F.4b)

def _small_world(rich):
    cfg = WorldConfig(hidden=8, layers=1, cond_layers=1, head_hidden=8, outlook=True, supplier_attention=True)
    return build_world_model({t: len(n) for t, n in rich.feature_names.items()},
                             {t: len(n) for t, n in rich.node_ids.items()}, list(rich.edge_index),
                             len(rich.global_feature_names), {t: len(c) for t, c in COND_COLUMNS.items()}, cfg)


def test_pretraining_targets_are_next_weeks_state(bank, rich):
    from hgwm.encoder.pretrain import next_state_targets, target_columns
    cols = target_columns(dict(rich.feature_names))
    for t, idx in cols.items():
        names = [rich.feature_names[t][i] for i in idx]
        assert not any(c.startswith(("hist_", "sum_")) for c in names)
        assert all(fr.role(t, c) != fr.STATIC for c in names)
    targets, has_next = next_state_targets(bank, cols)
    torch.testing.assert_close(targets[NS][50], bank.x[NS][51][..., cols[NS]])
    assert not has_next[len(bank.weeks) - 1] and torch.isnan(targets[NS][len(bank.weeks) - 1]).all()


def test_pretraining_moves_only_the_encoder_and_finetune_groups(bank, rich):
    from hgwm.encoder.pretrain import PretrainConfig, encoder_parameters, pretrain_encoder
    from hgwm.operators.train import _param_groups
    model = _small_world(rich)
    enc0 = [p.detach().clone() for p in encoder_parameters(model)]
    head0 = [p.detach().clone() for p in model.heads.parameters()]
    rows = torch.arange(10, 60)
    res = pretrain_encoder(model, bank, dict(rich.feature_names), rows, torch.arange(150, 170),
                           PretrainConfig(max_epochs=2, batch_graphs=16))
    assert res["epochs"] == 2 and np.isfinite(res["validation"])
    assert any(not torch.equal(a, b) for a, b in zip(enc0, encoder_parameters(model)))
    assert all(torch.equal(a, b) for a, b in zip(head0, model.heads.parameters()))          # heads untouched
    cfg = SimpleCfg(lr=1e-3, encoder_lr_scale=0.1)
    groups = _param_groups(model, cfg)
    assert len(groups) == 2 and groups[1]["lr"] == pytest.approx(1e-4)
    groups = _param_groups(model, SimpleCfg(lr=1e-3, encoder_lr_scale=0.0))
    assert len(groups) == 1 and not any(p.requires_grad for p in encoder_parameters(model))


class SimpleCfg:
    def __init__(self, lr, encoder_lr_scale):
        self.lr, self.encoder_lr_scale = lr, encoder_lr_scale
