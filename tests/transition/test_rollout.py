"""Phase 6: re-encoding, the world-model step, rollouts and ensembles."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hgwm.encoder.config import EncoderConfig, compact
from hgwm.encoder.normalize import fit_scaler
from hgwm.encoder.rebuild import rebuild_features
from hgwm.operators.model import build_operator_model
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.inputs import ActionSchedule, WeekActions
from hgwm.transition.rollout import ensemble_rollout, rollout, summarise
from hgwm.transition.rollout_state import OrderBook, expand_state
from hgwm.transition.step import expedite_moves, world_model_step
from hgwm.transition.week_operators import (
    ModelOperators,
    OracleOperators,
    RuleOperators,
)

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-6


@pytest.fixture(scope="module")
def world(seed_ds, seed_tensors, schema):
    return HistoryWorld(seed_ds, seed_tensors, schema, customer_patience(ROOT / "config" / "data_gen.yaml"))


@pytest.fixture(scope="module")
def scaler(seed_tensors):
    return fit_scaler(seed_tensors, (1, 181))


def _edges(world):
    return {k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in world.tensors.edge_index.items()}


def _model_ops(world, scaler, seed=0, sample=True, gen_seed=0):
    torch.manual_seed(seed)
    t = world.tensors
    model = build_operator_model({k: len(n) for k, n in t.feature_names.items()}, list(t.edge_index),
                                 len(t.global_feature_names), compact(EncoderConfig(hidden_dim=16, latent_dim=16)),
                                 hidden=16, dropout=0.0)
    for p in model.heads.parameters():               # move off the zero init: arbitrary operator outputs
        torch.nn.init.normal_(p, std=0.5)
    return ModelOperators(model, scaler, world.rc, world.constant_yield(182), _edges(world),
                          torch.Generator().manual_seed(gen_seed), sample=sample)


def _inputs(world, t0, h):
    weeks = range(t0 + 1, t0 + h + 1)
    return world.schedule(weeks), {w: world.exogenous(w) for w in weeks}


def _assert_rows_equal_history(world, state, b=0):
    rows, _ = rebuild_features(world.rc, state)
    pos = world.tensors.week_position(state.week)
    for t, v in rows.items():
        ref = torch.from_numpy(np.asarray(world.tensors.x[t][pos], dtype=np.float64))
        got = v[b] if v.dim() == 3 else v
        rel = ((got - ref).abs() / (ref.abs() + 1)).max(0).values
        bad = [world.tensors.feature_names[t][j] for j in torch.nonzero(rel > 1e-5).flatten().tolist()]
        assert not bad, f"week {state.week} {t}: {bad}"


# --------------------------------------------------------------------------- 6.2 re-encoding

def test_rebuilt_features_equal_the_etl_every_week(world):
    """The encoder reads a rebuilt state exactly as it reads history."""
    for w in world.ds.weeks:
        st = world.state_at(w)
        _assert_rows_equal_history(world, st)
        torch.testing.assert_close(st.book.physical(w, st.wm.horizon), st.wm.pipeline, rtol=0, atol=TOL)


# --------------------------------------------------------------------------- 6.7 oracle + conservation

@pytest.mark.parametrize("t0", [20, 150, 240])
def test_oracle_rollout_reproduces_history(world, t0):
    policy, exo = _inputs(world, t0, 8)
    traj = rollout(expand_state(world.state_at(t0), 2), policy, exo,
                   OracleOperators(world.replay, world.tensors), world.rc, 8)
    for st in traj.states:
        ref, _ = world.actual(st.week)
        for b in range(2):
            torch.testing.assert_close(st.wm.on_hand[b], ref.on_hand, rtol=0, atol=TOL)
            torch.testing.assert_close(st.wm.pipeline[b], ref.pipeline, rtol=0, atol=TOL)
            torch.testing.assert_close(st.wm.backlog.total()[b], ref.backlog.total(), rtol=0, atol=TOL)
        _assert_rows_equal_history(world, st)


def test_arbitrary_operators_and_actions_stay_physical(world, scaler):
    """Random operator weights and random decisions: non-negative, conserved (checked inside the
    bookkeeping every week), and the order book always agrees with the bookkeeping pipeline."""
    g = torch.Generator().manual_seed(1)
    t0, h = 120, 8
    _, exo = _inputs(world, t0, h)
    n = world.net.n
    acts = {w: WeekActions(torch.rand(n, generator=g, dtype=torch.float64) * 600 * world.net.is_make,
                           torch.rand(n, generator=g, dtype=torch.float64) * 3000 * ~world.net.is_make)
            for w in exo}
    traj = rollout(expand_state(world.state_at(t0, known_only=True), 6), ActionSchedule(acts), exo,
                   _model_ops(world, scaler), world.rc, h)
    for st in traj.states:
        assert (st.wm.on_hand >= -TOL).all() and (st.wm.pipeline >= -TOL).all()
        assert (st.wm.backlog.total() >= -TOL).all()
        torch.testing.assert_close(st.book.physical(st.week, st.wm.horizon), st.wm.pipeline, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- batching, seeds, ensembles

def test_batched_equals_one_by_one(world, scaler):
    policy, exo = _inputs(world, 190, 4)
    for ops in (RuleOperators(world.rc, world.constant_yield(182)), _model_ops(world, scaler, sample=False)):
        many = rollout(expand_state(world.state_at(190, True), 3), policy, exo, ops, world.rc, 4).series(world.rc)
        one = rollout(expand_state(world.state_at(190, True), 1), policy, exo, ops, world.rc, 4).series(world.rc)
        for k in many:
            torch.testing.assert_close(many[k], one[k].expand_as(many[k]))


def test_same_seed_same_paths_and_sampling_varies(world, scaler):
    """Delays are sampled: same generator seed -> same paths; another seed -> other arrivals."""
    policy, exo = _inputs(world, 183, 8)
    start = world.state_at(183, True)

    def arrivals(gen_seed):
        ops = _model_ops(world, scaler, gen_seed=gen_seed)
        last = ops.model.heads.lead_time.net[-1]
        torch.nn.init.zeros_(last.weight)                 # equal odds for every delay class
        torch.nn.init.zeros_(last.bias)
        traj = rollout(expand_state(start, 8), policy, exo, ops, world.rc, 8)
        return traj.states[-1].book.arrival
    torch.testing.assert_close(arrivals(5), arrivals(5))
    assert not torch.equal(arrivals(5), arrivals(6))


def test_ensemble_of_identical_members_has_no_spread(world, scaler):
    policy, exo = _inputs(world, 183, 4)
    ops = _model_ops(world, scaler, sample=False)
    series = ensemble_rollout(world.state_at(183, True), policy, exo, [ops, ops], 3, world.rc, 4)
    s = summarise(series)
    assert series["on_hand"].shape == (4, 6, world.net.n)
    torch.testing.assert_close(s["on_hand"]["p10"], s["on_hand"]["p90"])
    torch.testing.assert_close(s["on_hand"]["mean"], s["on_hand"]["p50"])


# --------------------------------------------------------------------------- start states, schedules, errors

def test_known_only_start_hides_future_delays(world):
    t = 190
    full, known = world.state_at(t), world.state_at(t, known_only=True)
    torch.testing.assert_close(known.wm.on_hand, full.wm.on_hand)
    open_ = known.book.open_at(t)
    expected = (known.book.promised - world.expedited_by(t)).clamp(min=t + 1)
    assert torch.equal(known.book.arrival[open_], expected[open_])
    assert torch.equal(known.book.delivered[open_], known.book.qty[open_])
    torch.testing.assert_close(known.book.physical(t, known.wm.horizon), known.wm.pipeline)
    torch.testing.assert_close(known.wm.pipeline.sum(), full.book.qty[full.book.open_at(t)].sum())


def test_por_schedule_drives_a_rollout(world):
    sched = world.por_schedule(183, 8)
    assert sorted(sched.actions) == list(range(184, 192))
    assert float(sum(a.plan.sum() for a in sched.actions.values())) > 0
    assert float(sum(a.ordered.sum() for a in sched.actions.values())) > 0
    _, exo = _inputs(world, 183, 8)
    traj = rollout(expand_state(world.state_at(183, True), 1), sched, exo,
                   RuleOperators(world.rc, world.constant_yield(182)), world.rc, 8)
    assert len(traj.states) == 8
    with pytest.raises(KeyError):
        sched(traj.states[-1], 300)


def test_expedite_of_a_closed_or_due_order_is_skipped(world):
    t = 183
    st = expand_state(world.state_at(t), 1)
    open_ = st.book.open_at(t)[0]
    i, s = (int(v) for v in torch.nonzero(open_)[0])
    placed = st.book.base_week + s
    moves, mask = expedite_moves(st, WeekActions(torch.zeros(world.net.n), torch.zeros(world.net.n),
                                                 ((i, placed), (i, placed - 25))), t + 1)
    due_soon = bool(st.book.arrival[0, i, s] < t + 3)
    assert bool(mask[0, i, s]) == (not due_soon)
    assert float(moves.sum()) == pytest.approx(float(st.book.delivered[0, i, s]) * (not due_soon))


def test_step_and_book_errors(world):
    st = expand_state(world.state_at(100), 1)
    policy, exo = _inputs(world, 100, 2)
    with pytest.raises(ValueError, match="week"):
        world_model_step(st, policy(st, 101), exo[102], RuleOperators(world.rc, world.constant_yield(99)), world.rc)
    book = OrderBook.empty((), 3, base_week=10, slots=2)
    with pytest.raises(ValueError, match="before"):
        book.slot(5)
    grown = book.grow(15)
    assert grown.slots == 6 and grown.grow(12) is grown
    with pytest.raises(ValueError, match="unbatched"):
        expand_state(expand_state(world.state_at(100), 2), 2)


# --------------------------------------------------------------------------- Phase 6E: hidden values

def test_model_rollout_ignores_the_hidden_supplier_values(world, scaler):
    """Garbling the generator's true OTIF / availability in the week inputs changes nothing:
    the operators read the order book's delivery record, the encoder gets zeros (scaler)."""
    from dataclasses import replace as _replace

    from hgwm.graph.schema import SUP
    policy, exo = _inputs(world, 190, 3)
    names = world.rc.feature_names[SUP]

    def garble(e):
        sup = e.node_rows[SUP].clone()
        for c in ("otif", "availability"):
            sup[:, names.index(c)] = 0.01
        return _replace(e, node_rows={**e.node_rows, SUP: sup})
    dirty = {w: garble(e) for w, e in exo.items()}
    start = expand_state(world.state_at(190, True), 2)
    a = rollout(start, policy, exo, _model_ops(world, scaler, sample=False), world.rc, 3).series(world.rc)
    b = rollout(start, policy, dirty, _model_ops(world, scaler, sample=False), world.rc, 3).series(world.rc)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
