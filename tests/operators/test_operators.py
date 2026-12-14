"""Phase 5: learned operators. Physical limits must hold for ANY input and ANY raw model output."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from hgwm.operators.apply import (
    lead_time_from_delay,
    run_lead_time,
    run_production_chain,
)
from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    LEADTIME_FEATURES,
    PRODUCTION_FEATURES,
    OperatorContext,
    allocation_features,
)
from hgwm.operators.heads import (
    DELAY_CLASSES,
    MLPOperators,
    delay_class,
    delay_expected,
    delay_mode,
    p_late,
    sample_delay,
)
from hgwm.operators.history import operator_tables
from hgwm.operators.known import RECORD_FEATURES, KnownTables
from hgwm.transition.bookkeeping import explode_bom, feasible_production
from hgwm.transition.network import build_wm_network

N, R = 7, 2
FAST = settings(max_examples=80, deadline=None)


@pytest.fixture(scope="module")
def ctx(graph, dataset):
    net = build_wm_network(graph)
    return OperatorContext.build(net, dataset.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())


@pytest.fixture(scope="module")
def tables(seed_tensors, seed_triples, seed_ds, seed_graph, schema, split_cfg):
    net = build_wm_network(seed_graph)
    c = OperatorContext.build(net, seed_ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())
    return operator_tables(seed_tensors, seed_triples, c, schema, KnownTables.from_dataset(seed_ds), split_cfg)


def vec(shape, hi):
    return arrays(np.int64, shape, elements=st.integers(0, hi)).map(lambda a: torch.tensor(a, dtype=torch.float64))


def garbage(seed: int):
    """An 'operator' returning arbitrary out-of-range numbers."""
    g = torch.Generator().manual_seed(seed)
    return lambda f: torch.randn(f.shape[:-1], generator=g, dtype=f.dtype) * 10


# --------------------------------------------------------------------------- acceptance properties

@FAST
@given(vec((N,), 400), vec((N,), 2000), vec((R,), 800), st.integers(0, 10_000), st.booleans())
def test_chain_respects_capacity_materials_and_ranges(ctx, plan, available, capacity, seed, whole):
    plan = torch.where(ctx.net.is_make, plan, torch.zeros_like(plan))
    out = run_production_chain(plan, available, capacity, torch.zeros(R, dtype=torch.float64), ctx,
                               garbage(seed), garbage(seed + 1), garbage(seed + 2), whole_units=whole)
    tol = 1e-6
    assert (explode_bom(out.alloc, ctx.net) <= available + tol).all()            # materials
    assert (out.alloc @ ctx.net.line_of <= capacity + tol).all()                 # capacity
    assert (out.started <= out.alloc + tol).all() and (out.good <= out.started + tol).all()
    assert (out.started >= 0).all() and (out.good >= 0).all()
    for frac in (out.granted, out.throughput, out.yield_frac):
        assert ((frac >= 0) & (frac <= 1)).all()
    assert (explode_bom(out.started, ctx.net) <= available + tol).all()          # production <= feasible
    if whole:
        assert torch.equal(out.started, out.started.round()) and torch.equal(out.good, out.good.round())


def test_no_operator_means_the_proportional_rule(ctx):
    plan = torch.tensor([200.0, 100, 300, 0, 0, 300, 0], dtype=torch.float64)
    available = torch.tensor([0.0, 0, 250, 150, 1000, 1000, 5000], dtype=torch.float64)
    capacity = torch.tensor([400.0, 1000], dtype=torch.float64)
    out = run_production_chain(plan, available, capacity, torch.zeros(R, dtype=torch.float64), ctx)
    torch.testing.assert_close(out.alloc, feasible_production(plan, available, capacity, ctx.net))
    torch.testing.assert_close(out.started, out.alloc)                         # r = 1, yield 1
    assert out.alloc[0] / plan[0] == pytest.approx(out.alloc[1] / plan[1])      # shared motors: same share


@FAST
@given(vec((N,), 3000), st.integers(0, 10_000))
def test_lead_time_at_least_one_week_and_fill_in_range(ctx, ordered, seed):
    ordered = torch.where(ctx.net.is_make, torch.zeros_like(ordered), ordered)
    quote = torch.full((N,), 4.0, dtype=torch.float64)
    one = torch.ones(N, dtype=torch.float64)
    out = run_lead_time(ordered, quote, torch.ones(N, len(RECORD_FEATURES), dtype=torch.float64), one * 100, torch.tensor(100.0, dtype=torch.float64),
                        torch.tensor(100.0, dtype=torch.float64), ctx, garbage(seed), garbage(seed + 1))
    assert (out.lead_time >= 1).all() and torch.equal(out.lead_time, out.lead_time.round())
    assert ((out.fill >= 0) & (out.fill <= 1)).all()
    assert (lead_time_from_delay([2, 4], [-9, 0.4]) == [1, 4]).all()


def test_features_have_names_and_batch(ctx):
    plan = torch.rand(3, N, dtype=torch.float64) * 100
    f = allocation_features(plan, torch.rand(3, N, dtype=torch.float64) * 500,
                            torch.rand(3, R, dtype=torch.float64) * 400, ctx)
    assert f.shape == (3, len(ctx.made), len(ALLOCATION_FEATURES)) and torch.isfinite(f).all()


# --------------------------------------------------------------------------- history tables + leakage

def test_tables_have_targets_in_range(tables):
    for df, target in ((tables.allocation, "granted_share"), (tables.production, "throughput"),
                       (tables.yield_, "yield"), (tables.lead_time, "fill")):
        assert len(df) > 150 and df[target].between(0, 1).all()
        assert set(df["split"]) == {"train", "validation", "test"}
    assert tables.lead_time["delay"].between(-2, 6).all()
    assert (tables.allocation["granted_share"] < 1).sum() > 30


def test_features_do_not_see_what_the_week_realised(seed_tensors, seed_triples, seed_graph, seed_ds, schema, tables):
    """Garble every realised label: the feature columns must not change."""
    labels = seed_triples.labels_production.copy()
    labels[["allocated", "started", "good"]] = labels[["allocated", "started", "good"]] * 0 + 7
    lt = seed_triples.labels_lead_time.copy()
    lt[["lead_time_wk", "qty_received", "fill_ratio"]] = 1
    garbled = replace(seed_triples, labels_production=labels, labels_lead_time=lt)
    net = build_wm_network(seed_graph)
    c = OperatorContext.build(net, seed_ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())
    again = operator_tables(seed_tensors, garbled, c, schema, KnownTables.from_dataset(seed_ds))
    pd.testing.assert_frame_equal(again.allocation[list(ALLOCATION_FEATURES)], tables.allocation[list(ALLOCATION_FEATURES)])
    pd.testing.assert_frame_equal(again.lead_time[list(LEADTIME_FEATURES)], tables.lead_time[list(LEADTIME_FEATURES)])


# --------------------------------------------------------------------------- delay distribution

def test_delay_classes_and_helpers():
    assert delay_class(np.array([-3, -1, 0, 0.4, 1, 2, 3, 7])).tolist() == [0, 0, 1, 1, 2, 3, 4, 4]
    probs = torch.tensor([[0.0, 0.7, 0.2, 0.1, 0.0], [0.1, 0.1, 0.1, 0.1, 0.6]], dtype=torch.float64)
    assert delay_mode(probs).tolist() == [0, 3]
    assert p_late(probs).tolist() == pytest.approx([0.3, 0.8])
    assert delay_expected(probs).tolist() == pytest.approx([0.4, 2.0])
    draws = sample_delay(probs.expand(500, 2, 5).reshape(1000, 5), torch.Generator().manual_seed(0))
    assert set(draws.tolist()) <= set(DELAY_CLASSES) and float((draws > 0).double().mean()) == pytest.approx(0.55, abs=0.06)


# --------------------------------------------------------------------------- MLP heads

def test_mlp_heads_ranges_and_gradient_to_the_encoding(ctx):
    torch.manual_seed(0)
    heads = MLPOperators(latent_dim=32).double()
    m = len(ctx.made)
    z = torch.randn(m, 32, dtype=torch.float64, requires_grad=True)
    plan = torch.tensor([200.0, 100, 300, 0, 0, 300, 0], dtype=torch.float64)
    available = 0.5 * explode_bom(plan, ctx.net)          # every material half short: 0 < proportional share < 1
    capacity = torch.tensor([1000.0, 2000], dtype=torch.float64)
    for p in heads.allocation.net[-1].parameters():                          # move off the zero init
        torch.nn.init.normal_(p)
    out = run_production_chain(plan, available, capacity, torch.zeros(R, dtype=torch.float64), ctx,
                               heads.bind("allocation", z), heads.bind("production", z), heads.bind("yield_", z))
    assert ((out.granted > 0) & (out.granted < 1)).all()
    out.good.sum().backward()
    assert z.grad is not None and float(z.grad.abs().sum()) > 0             # trains jointly with the encoder
    k = len(ctx.bought)
    zb = torch.randn(k, 32, dtype=torch.float64)
    probs, fill = heads.lead_time(zb, torch.randn(k, len(LEADTIME_FEATURES), dtype=torch.float64) * 50)
    assert probs.shape == (k, len(DELAY_CLASSES)) and torch.allclose(probs.sum(-1), torch.ones(k, dtype=probs.dtype))
    assert ((fill > 0) & (fill < 1)).all()
    ordered = torch.where(ctx.net.is_make, torch.zeros(N, dtype=torch.float64), torch.full((N,), 500.0, dtype=torch.float64))
    one = torch.ones(N, dtype=torch.float64)
    lt = run_lead_time(ordered, one * 4, torch.ones(N, len(RECORD_FEATURES), dtype=torch.float64), one * 100, torch.tensor(100.0, dtype=torch.float64),
                       torch.tensor(100.0, dtype=torch.float64), ctx, *heads.bind_lead_time(zb))
    assert (lt.lead_time >= 1).all() and torch.equal(lt.lead_time, lt.lead_time.round())
    with pytest.raises(ValueError, match="bind_lead_time"):
        heads.bind("lead_time", zb)
    heads.production.set_normalization(np.random.default_rng(0).normal(5, 2, (50, len(PRODUCTION_FEATURES))))
    assert float(heads.production.std.min()) > 1


def test_untrained_allocation_head_is_the_proportional_rule(ctx, tables):
    """The approved fallback is the starting point; training learns only the deviations."""
    heads = MLPOperators(latent_dim=32).double().eval()
    f = torch.tensor(tables.allocation[list(ALLOCATION_FEATURES)].to_numpy())
    g = heads.allocation(torch.randn(len(f), 32, dtype=torch.float64), f)
    prop = f[:, ALLOCATION_FEATURES.index("proportional_share")]
    assert torch.equal(g, prop.clamp(0, 1))
