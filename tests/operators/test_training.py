"""Phase 5R: encoder + MLP heads trained jointly. Gradients, batching, training, persistence."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from hgwm.encoder.config import EncoderConfig, OperatorTrainConfig, compact
from hgwm.encoder.dataset import build_graph_bank, state_graph
from hgwm.encoder.gnn import GraphEncoder, build_encoder, parameter_count
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split
from hgwm.graph.schema import NS
from hgwm.operators.evaluate import average_predictions, ensemble_spread, unit_metrics
from hgwm.operators.features import OperatorContext
from hgwm.operators.heads import MLPOperators
from hgwm.operators.history import operator_tables, stack_tables
from hgwm.operators.known import KnownTables
from hgwm.operators.model import (
    OperatorModel,
    build_operator_model,
    load_operator_model,
    save_operator_model,
)
from hgwm.operators.train import (
    LOSSES,
    TrainingData,
    evaluate,
    forward_rows,
    losses,
    predict,
    set_head_normalization,
    train_operator_model,
)
from hgwm.transition.network import build_wm_network

CFG = compact(EncoderConfig(dropout=0.0))


@pytest.fixture(scope="module")
def setup(seed_tensors, seed_triples, seed_ds, seed_graph, schema, split_cfg):
    net = build_wm_network(seed_graph)
    ctx = OperatorContext.build(net, seed_ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())
    tables = stack_tables({"seed_0": operator_tables(seed_tensors, seed_triples, ctx, schema,
                                                     KnownTables.from_dataset(seed_ds), split_cfg)})
    scaler = fit_scaler(seed_tensors, state_weeks_for_split(split_cfg, "train"))
    bank = build_graph_bank({"seed_0": seed_tensors}, scaler)
    return TrainingData.build(tables, bank, net), scaler


def _model(tensors, enc=CFG, seed=0) -> OperatorModel:
    torch.manual_seed(seed)
    return build_operator_model({t: len(n) for t, n in tensors.feature_names.items()}, list(tensors.edge_index),
                                len(tensors.global_feature_names), enc, hidden=16, dropout=0.0)


def _rows(data, split, n_graphs=24):
    graphs = data.graphs(split)[:n_graphs]
    keep = set(graphs.tolist())
    idx = {k: r.index(split)[[int(g) in keep for g in r.graph_row[r.index(split)]]] for k, r in data.rows.items()}
    return graphs, idx


# --------------------------------------------------------------------------- compact encoder

def test_compact_encoder_sizes_and_validation(seed_tensors):
    assert parameter_count(build_encoder(seed_tensors)) == 31_840
    assert parameter_count(build_encoder(seed_tensors, compact(EncoderConfig()))) == 9_024
    with pytest.raises(ValueError, match="latent_dim == hidden_dim"):
        EncoderConfig(output_layer=False, latent_dim=16)
    with pytest.raises(ValueError, match="rgcn only"):
        EncoderConfig(kind="hgt", num_bases=2)


# --------------------------------------------------------------------------- graph bank

def test_bank_batch_equals_one_graph_at_a_time(setup, seed_tensors):
    """Dense batching must give exactly the encoder output of each graph on its own."""
    data, scaler = setup
    enc = build_encoder(seed_tensors, CFG).eval()
    weeks = [10, 11, 150]
    rows = torch.tensor([data.bank.row(0, w) for w in weeks])
    x, e, g, b = data.bank.batch(rows)
    z = enc(x, e, g, b)[NS].reshape(len(weeks), -1, CFG.latent_dim)
    for i, w in enumerate(weeks):
        alone = enc.encode(state_graph(seed_tensors, scaler, w))[NS]
        torch.testing.assert_close(z[i], alone, rtol=1e-5, atol=1e-5)


def test_bank_errors(setup, seed_tensors):
    data, scaler = setup
    with pytest.raises(KeyError):
        data.bank.row(0, 10_000)
    with pytest.raises(KeyError):
        data.bank.rows(np.array([0]), np.array([10_000]))
    shifted = replace(seed_tensors, weeks=seed_tensors.weeks + 1)
    with pytest.raises(ValueError, match="same network"):
        build_graph_bank({"a": seed_tensors, "b": shifted}, scaler)


# --------------------------------------------------------------------------- gradients + losses

def test_gradient_reaches_the_encoder_parameters(setup, seed_tensors):
    """The point of MLP-only operators: the operator losses train the encoder."""
    data, _ = setup
    model = _model(seed_tensors, EncoderConfig(dropout=0.0))          # full variant: every kind of weight
    set_head_normalization(model, data)
    graphs, idx = _rows(data, "train")
    parts = losses(data, forward_rows(model, data, graphs, idx), idx)
    assert set(parts) == set(LOSSES)
    torch.stack(list(parts.values())).sum().backward()
    last = len(model.encoder.layers) - 1
    for name, p in model.encoder.named_parameters():
        unused = name.startswith((f"layers.{last}.", "head.")) and f".{NS}." not in name
        if not unused:            # only the last layer's non-SKU outputs never reach a SKU's z
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, name
    assert all(float(p.grad.abs().sum()) > 0 for p in model.encoder.proj.parameters())   # every node type


def test_features_only_model_has_zero_z(setup, seed_tensors):
    data, _ = setup
    model = OperatorModel(None, MLPOperators(latent_dim=32))
    z = model.encode(data.bank, torch.tensor([0, 1]))
    assert z.shape == (2, data.bank.x[NS].shape[1], 32) and float(z.abs().sum()) == 0
    with pytest.raises(ValueError, match="latent"):
        OperatorModel(GraphEncoder({t: len(n) for t, n in seed_tensors.feature_names.items()},
                                   list(seed_tensors.edge_index), 4, EncoderConfig(latent_dim=16)),
                      MLPOperators(latent_dim=32))


def test_baselines_are_relative_one(setup):
    """Each loss is scaled so that the baseline itself scores 1.0."""
    data, _ = setup
    assert set(data.baseline) == set(LOSSES) and all(v > 0 for v in data.baseline.values())


# --------------------------------------------------------------------------- training + persistence

def test_short_training_lowers_the_loss_and_round_trips(setup, seed_tensors, tmp_path):
    data, _ = setup
    model = _model(seed_tensors)
    set_head_normalization(model, data)
    before = evaluate(model, data, "train")["total"]
    cfg = OperatorTrainConfig(hidden=16, dropout=0.0, lr=1e-2, max_epochs=6, patience=6, batch_graphs=32)
    res = train_operator_model(model, data, cfg, seed=0)
    after = evaluate(res.model, data, "train")["total"]
    assert after < before and 1 <= res.best_epoch <= 6 and len(res.history) >= res.best_epoch
    spec = {"in_dims": {t: len(n) for t, n in seed_tensors.feature_names.items()},
            "edge_types": [list(e) for e in seed_tensors.edge_index],
            "global_dim": len(seed_tensors.global_feature_names), "encoder": CFG.model_dump(),
            "hidden": 16, "dropout": 0.0}
    save_operator_model(res.model, tmp_path, spec)
    again, meta = load_operator_model(tmp_path)
    a, b = predict(res.model, data, "validation"), predict(again, data, "validation")
    np.testing.assert_array_equal(a["allocation"]["pred"], b["allocation"]["pred"])
    np.testing.assert_array_equal(a["lead_time"]["probs"], b["lead_time"]["probs"])
    assert meta["hidden"] == 16


def test_unit_metrics_match_the_baselines_when_predicting_them(setup):
    data, _ = setup
    model = OperatorModel(None, MLPOperators(32)).eval()
    set_head_normalization(model, data)
    p = predict(model, data, "validation")             # untrained allocation head = proportional rule
    m = unit_metrics(data, p)
    a = m["allocation"]
    assert a["mae_units"] == pytest.approx(a["baseline_proportional_mae_units"], rel=1e-5)
    lt = m["lead_time"]
    assert 0 <= lt["exact_week_share"] <= 1 and lt["orders"] > 0
    spread = ensemble_spread([p, p], data)
    assert spread["allocation_std_units_mean"] == 0 and spread["members"] == 2
    mean = average_predictions([p, p])
    np.testing.assert_allclose(mean["allocation"]["pred"], p["allocation"]["pred"])


def test_unit_metrics_on_a_subset_of_rows(setup):
    data, _ = setup
    model = OperatorModel(None, MLPOperators(32)).eval()
    set_head_normalization(model, data)
    p = predict(model, data, "validation")
    full = unit_metrics(data, p)
    early = unit_metrics(data, p, row_filter=lambda df: (df["week"] < 200).to_numpy())
    assert 0 < early["allocation"]["rows"] < full["allocation"]["rows"]
    assert 0 < early["lead_time"]["orders"] < full["lead_time"]["orders"]
