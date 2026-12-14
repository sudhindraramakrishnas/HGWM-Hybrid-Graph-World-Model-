"""Phase 3: encoder inputs, scaling, dataset and the R-GCN / HGT encoder."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
import torch

from hgwm.encoder.config import EncoderConfig, ModelConfigError, load_model_config
from hgwm.encoder.dataset import example_graphs, loader, split_weeks
from hgwm.encoder.gnn import build_encoder, parameter_count
from hgwm.encoder.inputs import POLICY, ROLLOUT, SCENARIO, STATE, STATIC, TAGS, rebuild_tag, rebuild_tags
from hgwm.encoder.normalize import FLAG, FeatureScaler, fit_scaler, state_weeks_for_split

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model_cfg():
    return load_model_config(ROOT / "config" / "model.yaml")


@pytest.fixture(scope="module")
def scaler(seed_tensors, split_cfg, model_cfg):
    return fit_scaler(seed_tensors, state_weeks_for_split(split_cfg), model_cfg.scaling)


@pytest.fixture(scope="module")
def train_graphs(seed_tensors, seed_triples, split_cfg, scaler):
    return example_graphs(seed_tensors, scaler, split_weeks(seed_triples, split_cfg, "train"))


# --------------------------------------------------------------------------- inputs contract

def test_every_input_column_has_a_rebuild_tag(seed_tensors):
    tags = rebuild_tags(seed_tensors.feature_names, seed_tensors.global_feature_names)
    for node_type, cols in tags.items():
        assert set(cols.values()) <= set(TAGS), node_type
    assert rebuild_tag("ns", "on_hand") == STATE and rebuild_tag("ns", "safety_stock") == POLICY
    assert rebuild_tag("ns", "forecast") == SCENARIO and rebuild_tag("res", "utilization") == ROLLOUT
    assert rebuild_tag("ns", "unit_cost") == STATIC and rebuild_tag("global", "price_steel") == SCENARIO


# --------------------------------------------------------------------------- scaling

def test_scaler_is_fitted_on_train_weeks_only(seed_tensors, split_cfg, model_cfg, scaler):
    assert scaler.fit_weeks == (1, 181)
    pos = seed_tensors.weeks > 181
    x = {t: np.where(pos[:, None, None], 1e6, a) for t, a in seed_tensors.x.items()}
    g = np.where(pos[:, None], 1e6, seed_tensors.global_x)
    garbled = replace(seed_tensors, x=MappingProxyType(x), global_x=g)
    again = fit_scaler(garbled, state_weeks_for_split(split_cfg), model_cfg.scaling)
    assert again.scales == scaler.scales


def test_scaled_train_inputs_are_standardised(seed_tensors, scaler):
    pos = (seed_tensors.weeks >= 1) & (seed_tensors.weeks <= 181)
    ns = scaler.transform("ns", seed_tensors.x["ns"][pos]).reshape(-1, len(scaler.columns["ns"]))
    for j, s in enumerate(scaler.scales["ns"]):
        col = ns[:, j]
        if s.kind == FLAG:
            assert set(np.unique(col)) <= {0.0, 1.0}
        elif col.std() > 1e-6:
            assert abs(col.mean()) < 1e-3 and abs(col.std() - 1) < 1e-3
    assert np.isfinite(scaler.transform("ns", seed_tensors.x["ns"])).all()


def test_scaler_round_trip_and_column_transform(scaler, seed_tensors, tmp_path):
    scaler.save(tmp_path / "scaler.json")
    back = FeatureScaler.load(tmp_path / "scaler.json")
    x = seed_tensors.x["ns"][50]
    np.testing.assert_array_equal(back.transform("ns", x), scaler.transform("ns", x))
    j = scaler.columns["ns"].index("on_hand")
    np.testing.assert_allclose(scaler.column_transform("ns", "on_hand", x[:, j]), scaler.transform("ns", x)[:, j])
    with pytest.raises(ValueError, match="columns"):
        scaler.transform("ns", x[:, :3])


# --------------------------------------------------------------------------- dataset + encoder

def test_graph_is_the_previous_weeks_state(seed_tensors, scaler, train_graphs):
    g = train_graphs[10]
    k = int(g.example_week)
    assert int(g.state_week) == k - 1
    expected = scaler.transform("ns", seed_tensors.x["ns"][seed_tensors.week_position(k - 1)])
    np.testing.assert_array_equal(g["ns"].x.numpy(), expected)
    assert len(train_graphs) == 181 and g.global_x.shape == (1, 4)


@pytest.mark.parametrize("kind", ["rgcn", "hgt"])
def test_output_shapes_single_and_batched(seed_tensors, train_graphs, kind):
    torch.manual_seed(0)
    enc = build_encoder(seed_tensors, EncoderConfig(kind=kind))
    z1 = enc.encode(train_graphs[0])
    assert {t: tuple(v.shape) for t, v in z1.items()} == {"ns": (7, 32), "res": (2, 32), "sup": (3, 32), "dem": (2, 32)}
    zb = enc.encode(next(iter(loader(train_graphs, 32))))
    assert zb["ns"].shape == (32 * 7, 32) and zb["res"].shape == (32 * 2, 32)
    assert all(torch.isfinite(v).all() for v in zb.values())


@pytest.mark.parametrize("kind", ["rgcn", "hgt"])
def test_gradients_reach_every_parameter(seed_tensors, train_graphs, kind):
    torch.manual_seed(0)
    enc = build_encoder(seed_tensors, EncoderConfig(kind=kind))
    z = enc.encode(next(iter(loader(train_graphs, 16))))
    sum((v ** 2).mean() for v in z.values()).backward()      # a dummy downstream loss
    for name, p in enc.named_parameters():
        assert p.grad is not None, name
        # HGT's attention prior gets no gradient for a relation where every target node has a single
        # incoming edge (softmax over one neighbour is always 1): ns -> sup "supplied_by" here.
        if kind == "hgt" and "p_rel" in name:
            continue
        assert float(p.grad.abs().sum()) > 0, name


def test_relabelling_nodes_permutes_the_output(seed_tensors, train_graphs):
    torch.manual_seed(0)
    enc = build_encoder(seed_tensors).eval()
    g = train_graphs[5]
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])                 # new position i holds old node perm[i]
    inv = torch.argsort(perm)
    x = dict(g.x_dict)
    x["ns"] = x["ns"][perm]
    edges = {}
    for (src, rel, dst), ei in g.edge_index_dict.items():
        ei = ei.clone()
        if src == "ns":
            ei[0] = inv[ei[0]]
        if dst == "ns":
            ei[1] = inv[ei[1]]
        edges[(src, rel, dst)] = ei
    with torch.no_grad():
        z = enc.encode(g)
        zp = enc(x, edges, g.global_x)
    torch.testing.assert_close(zp["ns"], z["ns"][perm])
    torch.testing.assert_close(zp["res"], z["res"])


def test_same_seed_same_encoder(seed_tensors, train_graphs):
    outs = []
    for _ in range(2):
        torch.manual_seed(42)
        enc = build_encoder(seed_tensors).eval()
        with torch.no_grad():
            outs.append(enc.encode(train_graphs[0])["ns"])
    torch.testing.assert_close(outs[0], outs[1])


def test_bad_inputs_raise(seed_tensors, train_graphs):
    enc = build_encoder(seed_tensors)
    g = train_graphs[0]
    with pytest.raises(ValueError, match="missing node types"):
        enc({"ns": g["ns"].x}, g.edge_index_dict, g.global_x)
    with pytest.raises(ValueError, match="global_x"):
        enc(g.x_dict, g.edge_index_dict, None)
    no_global = build_encoder(seed_tensors, EncoderConfig(use_global=False))
    assert no_global(g.x_dict, g.edge_index_dict)["ns"].shape == (7, 32)


def test_parameter_count_and_config(seed_tensors, model_cfg, tmp_path):
    enc = build_encoder(seed_tensors, model_cfg.encoder)
    assert 20_000 < parameter_count(enc) < 45_000
    assert model_cfg.encoder.latent_dim == 32 and model_cfg.encoder.layers == 2
    bad = tmp_path / "model.yaml"
    bad.write_text("encoder: {kind: transformer}\n", encoding="utf-8")
    with pytest.raises(ModelConfigError):
        load_model_config(bad)
    with pytest.raises(ModelConfigError):
        load_model_config(tmp_path / "missing.yaml")


def test_latent_carries_a_learnable_signal(seed_tensors, seed_triples, scaler, train_graphs):
    """Smoke test, not a quality claim: z + a linear head can learn next week's stock."""
    torch.manual_seed(0)
    enc = build_encoder(seed_tensors)
    head = torch.nn.Linear(32, 1)
    nxt = seed_triples.next_state.set_index(["week", "node_id"])["on_hand"]
    ids = list(seed_tensors.node_ids["ns"])
    target = torch.tensor(np.concatenate([
        scaler.column_transform("ns", "on_hand", nxt.loc[[(int(g.example_week), n) for n in ids]].to_numpy())
        for g in train_graphs]), dtype=torch.float32)
    batch = next(iter(loader(train_graphs, len(train_graphs))))
    opt = torch.optim.Adam([*enc.parameters(), *head.parameters()], lr=1e-2)
    losses = []
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(head(enc.encode(batch)["ns"]).squeeze(-1), target)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] <= 0.5 * losses[0], (losses[0], losses[-1])
