"""Phase 6E test E: operators read only z + action + exogenous; z joins item and line / supplier."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hgwm.encoder.config import EncoderConfig, compact
from hgwm.encoder.dataset import build_graph_bank
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split
from hgwm.graph.schema import NS, RES, SUP
from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    LEADTIME_FEATURES,
    PRODUCTION_FEATURES,
    SPEC_INPUTS,
    head_columns,
)
from hgwm.operators.heads import MLPOperators
from hgwm.operators.known import RECORD_FEATURES, KnownTables, with_supplier_record
from hgwm.operators.model import OperatorModel, build_operator_model, item_context
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.rollout_state import expand_state
from hgwm.transition.week_operators import ModelOperators

ROOT = Path(__file__).resolve().parents[2]


def test_spec_columns_are_action_and_exogenous_only():
    state_like = {"proportional_share", "material_cover", "demand_share", *RECORD_FEATURES, "is_finished",
                  "log_unit_cost"}
    for head, names in SPEC_INPUTS.items():
        assert not state_like & set(names), head
    assert head_columns("full", "lead_time") == tuple(range(len(LEADTIME_FEATURES)))
    assert [LEADTIME_FEATURES[i] for i in head_columns("spec", "lead_time")] == list(SPEC_INPUTS["lead_time"])
    with pytest.raises(ValueError, match="feature set"):
        head_columns("other", "allocation")


def test_spec_heads_ignore_the_other_columns():
    torch.manual_seed(0)
    heads = MLPOperators(latent_dim=8, feature_set="spec").double().eval()        # no dropout
    for p in heads.parameters():
        torch.nn.init.normal_(p, std=0.5)
    z = torch.randn(5, 8, dtype=torch.float64)
    f_alloc = torch.rand(5, len(ALLOCATION_FEATURES), dtype=torch.float64)
    f_prod = torch.rand(5, len(PRODUCTION_FEATURES), dtype=torch.float64)
    f_lt = torch.rand(5, len(LEADTIME_FEATURES), dtype=torch.float64)

    def garble(f, keep):
        g = torch.rand_like(f) * 9
        g[..., list(keep)] = f[..., list(keep)]
        return g
    prop = ALLOCATION_FEATURES.index("proportional_share")      # fixed rule in the output, not an input
    keep_a = (*head_columns("spec", "allocation"), prop)
    torch.testing.assert_close(heads.allocation(z, f_alloc), heads.allocation(z, garble(f_alloc, keep_a)))
    torch.testing.assert_close(heads.production(z, f_prod),
                               heads.production(z, garble(f_prod, head_columns("spec", "production"))))
    a, b = heads.lead_time(z, f_lt), heads.lead_time(z, garble(f_lt, head_columns("spec", "lead_time")))
    torch.testing.assert_close(a[0], b[0])
    heads.lead_time.set_normalization(np.random.default_rng(0).normal(3, 2, (40, len(LEADTIME_FEATURES))))
    assert heads.lead_time.mean.shape == (len(SPEC_INPUTS["lead_time"]),)


def test_item_context_joins_line_and_supplier():
    L = 3
    z = {NS: torch.arange(4 * L, dtype=torch.float32).reshape(4, L), RES: torch.full((2, L), 100.0),
         SUP: torch.full((1, L), -5.0)}
    z[RES][1] = 200.0
    edges = {(NS, "consumes", RES): torch.tensor([[0, 1], [1, 0]]),        # item 0 on line 1, item 1 on line 0
             (SUP, "supplies", NS): torch.tensor([[0], [2]])}             # supplier 0 -> item 2
    out = item_context(z, edges, b=1)[0]
    assert out.shape == (4, 2 * L)
    torch.testing.assert_close(out[:, :L], z[NS])
    assert (out[0, L:] == 200).all() and (out[1, L:] == 100).all() and (out[2, L:] == -5).all()
    assert (out[3, L:] == 0).all()                                          # neither: zeros
    with pytest.raises(ValueError, match="latent"):
        OperatorModel(build_operator_model({NS: 2, RES: 2, SUP: 2}, [], 0, EncoderConfig(latent_dim=8,
                      hidden_dim=8, use_global=False), 8, 0.0).encoder, MLPOperators(8), context=True)


def test_rollout_encoding_equals_training_encoding(seed_ds, seed_tensors, schema, split_cfg):
    """A history state encoded by ModelOperators (rebuilt rows + book record) equals the bank row."""
    prefix = schema.node_types[SUP].id_prefix
    tensors = with_supplier_record(seed_tensors, KnownTables.from_dataset(seed_ds), prefix)
    assert tensors.feature_names[SUP][-len(RECORD_FEATURES):] == RECORD_FEATURES
    scaler = fit_scaler(tensors, state_weeks_for_split(split_cfg, "train"))
    bank = build_graph_bank({"seed_0": tensors}, scaler)
    torch.manual_seed(0)
    model = build_operator_model({t: len(n) for t, n in tensors.feature_names.items()}, list(tensors.edge_index),
                                 len(tensors.global_feature_names), compact(EncoderConfig(hidden_dim=16, latent_dim=16)),
                                 hidden=16, dropout=0.0, feature_set="spec", context=True).eval()
    world = HistoryWorld(seed_ds, seed_tensors, schema, customer_patience(ROOT / "config" / "data_gen.yaml"))
    ops = ModelOperators(model, scaler, world.rc, world.constant_yield(182), bank.edge_index)
    for week in (40, 150, 200):
        got = ops.encode(expand_state(world.state_at(week), 2))
        with torch.no_grad():
            ref = model.encode(bank, torch.tensor([bank.row(0, week)]))
        assert got.shape == (2, world.net.n, 32)
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(got[1], ref[0], rtol=1e-4, atol=1e-4)
