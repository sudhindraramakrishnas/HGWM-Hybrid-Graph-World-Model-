"""Phase 6F.8: world-model rollouts - inputs rebuilt from the rollout state, world operators."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hgwm.data.feature_roles import GLOBAL
from hgwm.encoder.dataset import build_graph_bank
from hgwm.encoder.history_summary import compact_history
from hgwm.encoder.normalize import fit_scaler
from hgwm.encoder.world import PHYSICS, WorldConfig, build_world_model
from hgwm.graph.schema import NS, SUP
from hgwm.operators.conditions import (
    COND_COLUMNS,
    ConditionScaler,
    attach_world,
    build_conditions,
    physics_bank,
)
from hgwm.operators.history import operator_tables
from hgwm.operators.known import KnownTables
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.rollout import rollout
from hgwm.transition.rollout_state import expand_state
from hgwm.transition.week_operators import operator_context
from hgwm.transition.world_inputs import WorldInputs
from hgwm.transition.world_operators import WorldOperators

ROOT = Path(__file__).resolve().parents[2]
WEEKS = (20, 60, 120, 175)


@pytest.fixture(scope="module")
def world(seed_ds, seed_tensors, schema):
    return HistoryWorld(seed_ds, seed_tensors, schema, customer_patience(ROOT / "config" / "data_gen.yaml"))


@pytest.fixture(scope="module")
def setup(world, seed_ds, seed_tensors, seed_triples, schema, split_cfg):
    """The training inputs (compact rich state, conditions, physics; history zeroed) and WorldInputs."""
    rich = compact_history(seed_tensors, seed_ds, schema)
    arrays = build_conditions(seed_ds, rich, schema)
    scaler = fit_scaler(rich, (1, 181))
    mask = (np.asarray(rich.weeks) >= 1) & (np.asarray(rich.weeks) <= 181)
    cs = ConditionScaler.fit([arrays], [mask])
    ctx = operator_context(world.rc)
    table = operator_tables(seed_tensors, seed_triples, ctx, schema, KnownTables.from_dataset(seed_ds), split_cfg)
    bank = attach_world(build_graph_bank({"seed_0": rich}, scaler), {"seed_0": arrays}, cs,
                        lambda x: scaler.transform(GLOBAL, x), rich.edge_attr)
    bank = physics_bank(table.allocation.assign(dataset="seed_0"), bank, world.net)
    inputs = WorldInputs.build(world.rc, ctx, seed_ds, seed_tensors, schema, scaler, cs)
    x = {}
    for t, v in bank.x.items():                       # the snapshot model: history inputs at 0
        v = v.clone()
        if inputs.zeroed.get(t):
            v[..., inputs.zeroed[t]] = 0.0
        x[t] = v
    return rich, arrays, replace(bank, x=x), inputs


def _model(rich, seed=0):
    torch.manual_seed(seed)
    model = build_world_model({t: len(n) for t, n in rich.feature_names.items()},
                              {t: len(n) for t, n in rich.node_ids.items()}, list(rich.edge_index),
                              len(rich.global_feature_names), {t: len(c) for t, c in COND_COLUMNS.items()},
                              WorldConfig(hidden=8, layers=2, cond_layers=1, dropout=0.0))
    for p in model.heads.parameters():                # move off the zero init: arbitrary operator outputs
        torch.nn.init.normal_(p, std=0.5)
    return model.eval()


def _week(world, w):
    k = w + 1
    return world.schedule([k]).actions[k], world.exogenous(k)


# --------------------------------------------------------------------------- 6F.8.4a rebuild = training inputs

@pytest.mark.parametrize("known_only", [False, True])
def test_rebuilt_state_rows_equal_the_training_inputs(world, setup, known_only):
    rich, _, _, inputs = setup
    for w in WEEKS:
        raw, g = inputs.raw_rows(world.state_at(w, known_only=known_only))
        pos = rich.week_position(w)
        for t, cols in inputs.columns.items():
            ref = torch.from_numpy(np.asarray(rich.x[t][pos], dtype=np.float64))
            rel = ((raw[t] - ref).abs() / (ref.abs() + 1)).max(0).values
            hist = set(inputs.zeroed.get(t, []))
            bad = [c for j, c in enumerate(cols) if j not in hist and rel[j] > 1e-5]
            assert not bad, f"week {w} {t}: {bad}"
        torch.testing.assert_close(g, torch.from_numpy(np.asarray(rich.global_x[pos], dtype=np.float64)))


def test_conditions_and_physics_equal_the_training_inputs(world, setup):
    _, arrays, bank, inputs = setup
    for w in WEEKS:
        acts, exo = _week(world, w)
        cond, cg = inputs.raw_conditions(acts, exo)
        pos = list(np.asarray(bank.weeks)).index(w)
        for t, v in cond.items():
            np.testing.assert_allclose(v.numpy(), arrays.cond[t][pos], rtol=1e-6, atol=1e-6, err_msg=f"week {w} {t}")
        np.testing.assert_allclose(cg.numpy(), arrays.cond_global[pos], rtol=1e-6, atol=1e-6)
        st = world.state_at(w)
        phys = inputs.physics(acts.plan, st.wm.on_hand + st.wm.pipeline[..., 0], cond["res"][:, 0])
        np.testing.assert_allclose(phys.numpy(), bank.phys[pos].numpy(), rtol=1e-5, atol=1e-5, err_msg=f"week {w}")


def test_rollout_encoding_equals_the_training_encoding(world, setup):
    """End to end: the world model reads a rebuilt state exactly as it read the training row."""
    rich, _, bank, inputs = setup
    model = _model(rich)
    for w in WEEKS:
        acts, exo = _week(world, w)
        st = world.state_at(w)
        rb = inputs.bank(st, acts, exo, st.wm.on_hand + st.wm.pipeline[..., 0])
        with torch.no_grad():
            got = model.encode(rb, torch.tensor([0]))
            ref = model.encode(bank, torch.tensor([bank.row(0, w)]))
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------- 6F.8.4c/d world operators in rollouts

def _ops(world, setup, gen_seed=0, sample=True, model_seed=0):
    rich, _, _, inputs = setup
    return WorldOperators(_model(rich, model_seed), inputs, world.rc, world.constant_yield(182),
                          torch.Generator().manual_seed(gen_seed), sample=sample)


def test_world_rollout_stays_non_negative_and_bounded(world, setup):
    t0, h = 120, 8
    weeks = range(t0 + 1, t0 + h + 1)
    tr = rollout(expand_state(world.state_at(t0, known_only=True), 6), world.schedule(weeks),
                 {w: world.exogenous(w) for w in weeks}, _ops(world, setup), world.rc, h)
    for s, f, o in zip(tr.states, tr.flows, tr.outcomes):
        assert (s.wm.on_hand >= -1e-6).all() and (s.wm.pipeline >= -1e-6).all()
        assert (s.wm.backlog.total() >= -1e-6).all()
        assert ((o.yield_frac >= 0) & (o.yield_frac <= 1)).all() and ((o.fill >= 0) & (o.fill <= 1)).all()
        assert (o.order_lead >= 1).all()
    assert len(tr.states) == h                         # conservation is checked inside every bookkeeping step


def test_world_rollout_batched_equals_one_by_one_and_is_reproducible(world, setup):
    t0, h = 60, 4
    weeks = range(t0 + 1, t0 + h + 1)
    pol, exo = world.schedule(weeks), {w: world.exogenous(w) for w in weeks}
    start = world.state_at(t0, known_only=True)
    batched = rollout(expand_state(start, 3), pol, exo, _ops(world, setup, sample=False), world.rc, h).series(world.rc)
    single = rollout(expand_state(start, 1), pol, exo, _ops(world, setup, sample=False), world.rc, h).series(world.rc)
    for k in batched:
        torch.testing.assert_close(batched[k][:, 1], single[k][:, 0], rtol=1e-6, atol=1e-6)
    a = rollout(expand_state(start, 4), pol, exo, _ops(world, setup, gen_seed=7), world.rc, h).series(world.rc)
    b = rollout(expand_state(start, 4), pol, exo, _ops(world, setup, gen_seed=7), world.rc, h).series(world.rc)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_world_operators_react_to_the_plan(world, setup):
    """A bigger week plan changes what the model allocates (the plan reaches stage 2 and the heads)."""
    t0 = 120
    ops = _ops(world, setup, sample=False)
    acts, exo = _week(world, t0)
    st = expand_state(world.state_at(t0, known_only=True), 1)
    avail = st.wm.on_hand + st.wm.pipeline[..., 0]
    base = ops(st, acts, exo, avail)
    more = ops(st, replace(acts, plan=acts.plan * 1.5), exo, avail)
    assert not torch.allclose(base.started, more.started)
    assert ops.encode(st, acts, exo, avail).shape[-1] == 2 * 8 + len(PHYSICS)
    assert NS in ops.inputs.columns and SUP in ops.inputs.zeroed


# --------------------------------------------------------------------------- 6F.8b calibrated bands

def _pools():
    from hgwm.transition.residuals import OpenOrderPool, ResidualPool, ResidualPools
    rng = np.random.default_rng(0)
    pred = rng.uniform(0.5, 1.0, 4000)
    actual = np.clip(pred + rng.normal(0, 0.02 + 0.2 * (1 - pred), pred.size), 0, 1)   # wider far from 1
    pool = ResidualPool.fit(pred, actual, n_bins=5)
    oo = OpenOrderPool.fit(np.array([0, 0, 1]), np.array([0.0, 2.0, 1.0]), np.array([1.0, 0.5, 1.0]), n_sup=3)
    return pred, actual, ResidualPools({op: pool for op in ("allocation", "production", "yield", "fill")},
                                       open_orders=oo)


def test_residual_pools_keep_the_binned_spread_and_round_trip(tmp_path):
    from hgwm.transition.residuals import ResidualPools
    _, _, pools = _pools()
    spread = pools.pools["fill"].spread()
    assert spread[0] > 2 * spread[-1]                   # low predictions draw wider residuals than near-1 ones
    p = torch.tensor([0.55, 0.99])
    draws = torch.stack([pools.sample("fill", p, torch.Generator().manual_seed(s)) for s in range(500)])
    assert ((draws >= 0) & (draws <= 1)).all()
    assert draws[:, 0].std() > 2 * draws[:, 1].std()
    pools.save(tmp_path / "r.json")
    back = ResidualPools.load(tmp_path / "r.json")
    assert back.pools["fill"].edges == pools.pools["fill"].edges
    assert back.open_orders.outcomes == pools.open_orders.outcomes
    with pytest.raises(ValueError):
        pools.with_persistent(1.5)


def test_noisy_world_rollout_is_reproducible_and_noise_off_is_unchanged(world, setup):
    _, _, pools = _pools()
    t0, h = 60, 4
    weeks = range(t0 + 1, t0 + h + 1)
    pol, exo = world.schedule(weeks), {w: world.exogenous(w) for w in weeks}
    start = world.state_at(t0, known_only=True)

    def run(noise, gen_seed, sample=True):
        rich, _, _, inputs = setup
        ops = WorldOperators(_model(rich), inputs, world.rc, world.constant_yield(182),
                             torch.Generator().manual_seed(gen_seed), sample=sample, noise=noise)
        return rollout(expand_state(start, 4), pol, exo, ops, world.rc, h).series(world.rc)
    a, b, c = run(pools, 3), run(pools, 3), run(pools, 4)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    assert any(not torch.allclose(a[k], c[k]) for k in a)            # other seed, other paths
    plain, off = run(None, 5, sample=False), run(pools, 5, sample=False)
    for k in plain:
        torch.testing.assert_close(plain[k], off[k], rtol=0, atol=0)  # sample=False ignores the noise
    assert (a["started"][:, 0] != a["started"][:, 1]).any()          # paths now differ in production


def test_sampled_open_orders_arrive_after_the_start_and_keep_conservation(world):
    from hgwm.transition.residuals import sample_open_orders
    _, _, pools = _pools()
    t0 = 120
    st = expand_state(world.state_at(t0, known_only=True), 50)
    sup_of = torch.where(world.rc.po_rows, world.rc.supplier_matrix.argmax(-1), torch.tensor(-1))
    out = sample_open_orders(st, pools.open_orders, sup_of, torch.Generator().manual_seed(0))
    open_ = st.book.open_at(t0) & world.rc.po_rows.unsqueeze(-1)
    assert (out.book.arrival[open_.expand_as(out.book.arrival)] >= t0 + 1).all()
    assert (out.book.delivered <= out.book.qty + 1e-9).all()
    lots = ~world.rc.po_rows                                           # made-part lots are untouched
    torch.testing.assert_close(out.book.arrival[:, lots], st.book.arrival[:, lots])
    torch.testing.assert_close(out.wm.pipeline, out.book.physical(t0, st.wm.horizon))
    if open_.any():
        assert out.wm.pipeline.std(0).sum() > 0                        # paths differ
