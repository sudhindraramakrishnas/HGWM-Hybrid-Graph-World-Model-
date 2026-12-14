"""Fixed bookkeeping: conservation and range invariants for random valid inputs (hypothesis)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from hgwm.transition.backlog import age_backlog, settle_balance
from hgwm.transition.bookkeeping import (
    capacity_bound, consume, dispatch_orders, expedite, explode_bom, explode_full, feasible_production,
    pipeline_advance, proportional_allocation, schedule,
)
from hgwm.transition.state import Backlog, BookkeepingError, WMState
from hgwm.transition.week import WeekInputs, bookkeeping_step

N, L, F, A = 7, 8, 2, 12
FAST = settings(max_examples=60, deadline=None)


def qty(shape, hi=500):
    return arrays(np.int64, shape, elements=st.integers(0, hi)).map(lambda a: torch.tensor(a, dtype=torch.float64))


# --------------------------------------------------------------------------- network + BOM

def test_network_matches_master_data(net):
    assert net.skus == ("A", "B", "C", "D", "E", "F", "G") and net.finished == ("A", "B")
    assert net.is_make.tolist() == [True, True, True, False, False, True, False]
    assert net.is_component_make.tolist() == [False, False, True, False, False, True, False]
    one_a = torch.zeros(N, dtype=torch.float64)
    one_a[0] = 1
    full = dict(zip(net.skus, explode_full(one_a, net).tolist()))
    assert full == {"A": 0, "B": 0, "C": 1, "D": 1, "E": 1, "F": 1, "G": 3}     # = Phase 1 bom_explode
    assert dict(zip(net.skus, explode_bom(one_a, net).tolist()))["G"] == 0       # direct level only


# --------------------------------------------------------------------------- pipeline

@FAST
@given(qty((N, L)))
def test_pipeline_advance_conserves(pipe):
    arrivals, after = pipeline_advance(pipe)
    torch.testing.assert_close(pipe.sum(), arrivals.sum() + after.sum())
    assert torch.equal(arrivals, pipe[:, 0]) and after[:, -1].abs().sum() == 0


@FAST
@given(qty((N, L)), qty((N,)), st.lists(st.integers(1, L), min_size=N, max_size=N),
       arrays(np.float64, (N,), elements=st.floats(0, 1)))
def test_dispatch_orders_accounts_for_every_unit(pipe, ordered, lead, fill):
    lead_t, fill_t = torch.tensor(lead, dtype=torch.float64), torch.tensor(fill)
    after, short = dispatch_orders(pipe, ordered, fill_t, lead_t)
    torch.testing.assert_close(after.sum(dim=-1) - pipe.sum(dim=-1) + short, ordered)
    i = int(ordered.argmax())
    assert after[i, lead[i] - 1] >= pipe[i, lead[i] - 1]


def test_schedule_rejects_bad_lead_times():
    q = torch.tensor([5.0, 0.0])
    with pytest.raises(BookkeepingError, match="lead time"):
        schedule(q, torch.tensor([0.0, 3.0]), 4)
    with pytest.raises(BookkeepingError, match="lead time"):
        schedule(q, torch.tensor([5.0, 3.0]), 4)
    assert schedule(q, torch.tensor([2.0, 99.0]), 4)[0, 1] == 5      # zero qty: lead ignored


@FAST
@given(qty((N, L)), st.data())
def test_expedite_moves_one_week_earlier_and_conserves(pipe, data):
    frac = data.draw(arrays(np.float64, (N, L), elements=st.floats(0, 1)))
    moves = pipe * torch.tensor(frac)
    moves[:, 0] = 0
    after = expedite(pipe, moves)
    torch.testing.assert_close(after.sum(), pipe.sum())
    assert (after >= -1e-9).all()


def test_expedite_rejects_impossible_moves():
    pipe = torch.zeros(1, 4, dtype=torch.float64)
    pipe[0, 2] = 10
    with pytest.raises(BookkeepingError, match="more than"):
        expedite(pipe, torch.tensor([[0.0, 0.0, 11.0, 0.0]], dtype=torch.float64))
    with pytest.raises(BookkeepingError, match="next week"):
        expedite(pipe, torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64))


# --------------------------------------------------------------------------- stock

@FAST
@given(qty((N,), 5000), qty((N,), 50))
def test_consume_conserves_or_raises(net, on_hand, started):
    used = explode_bom(started, net)
    if bool((used <= on_hand).all()):
        after, consumed = consume(on_hand, started, net)
        torch.testing.assert_close(on_hand - consumed, after)
        assert (after >= 0).all()
    else:
        with pytest.raises(BookkeepingError, match="exceeds"):
            consume(on_hand, started, net)


# --------------------------------------------------------------------------- feasibility

def _made(plan, net):
    return torch.where(net.is_make, plan, torch.zeros_like(plan))


@FAST
@given(qty((N,), 400), qty((2,), 600))
def test_capacity_bound_respects_lines_and_keeps_proportions(net, plan, cap):
    plan = _made(plan, net)
    out = capacity_bound(plan, cap, net)
    load = out @ net.line_of
    assert (load <= cap + 1e-6).all() and (out <= plan + 1e-9).all()
    for r in range(2):
        on_line = net.line_of[:, r] > 0
        if (plan @ net.line_of)[r] <= cap[r]:
            assert torch.equal(out[on_line], plan[on_line])
        else:
            ratios = out[on_line & (plan > 0)] / plan[on_line & (plan > 0)]
            if ratios.numel():
                torch.testing.assert_close(ratios, torch.full_like(ratios, float(ratios[0])))
    whole = capacity_bound(plan, cap, net, whole_units=True)
    assert (whole == whole.round()).all() and (whole @ net.line_of <= cap + 1e-6).all()


@FAST
@given(qty((N,), 300), qty((N,), 600), qty((2,), 800))
def test_allocation_and_feasible_never_exceed_materials_or_plan(net, plan, avail, cap):
    plan = _made(plan, net)
    alloc = proportional_allocation(plan, avail, net)
    assert (explode_bom(alloc, net) <= avail + 1e-6).all() and (alloc <= plan + 1e-9).all()
    feas = feasible_production(plan, avail, cap, net, whole_units=True)
    assert (feas @ net.line_of <= cap + 1e-6).all() and (explode_bom(feas, net) <= avail + 1e-6).all()
    assert (feas == feas.round()).all()


def test_allocation_is_plan_when_ample_and_proportional_when_scarce(net):
    plan = torch.tensor([100.0, 50, 0, 0, 0, 0, 0], dtype=torch.float64)
    ample = torch.full((N,), 1e6, dtype=torch.float64)
    assert torch.equal(proportional_allocation(plan, ample, net), plan)
    scarce = ample.clone()
    scarce[net.index("D")] = 75                       # motors for half of the 150 pumps
    alloc = proportional_allocation(plan, scarce, net)
    assert alloc[0] / plan[0] == pytest.approx(0.5) and alloc[1] / plan[1] == pytest.approx(0.5)


# --------------------------------------------------------------------------- backlog

def _backlog(on_time=None, cancel=None, lump=None, release=None):
    z = torch.zeros(F, A, dtype=torch.float64)
    pick = lambda x: z.clone() if x is None else x   # noqa: E731
    return Backlog(pick(on_time), pick(cancel), pick(lump), pick(release))


ON_TIME = torch.tensor([[1.0, 0, 0], [1.0, 0, 0]], dtype=torch.float64)
FAR = torch.tensor([10.0, 10.0], dtype=torch.float64)
PATIENT = torch.tensor([99.0, 99.0], dtype=torch.float64)


@FAST
@given(qty((F,), 300), qty((F, A), 40), qty((F,), 300))
def test_simple_backlog_formula(stock, lots, demand):
    lots[:, -1] = 0                                   # room to age
    b = _backlog(on_time=lots)
    r = settle_balance(stock, b, demand, ON_TIME, FAR, PATIENT)
    torch.testing.assert_close(r.backlog.total(), (b.total() + demand - stock).clamp_min(0))
    torch.testing.assert_close(r.shipped, torch.minimum(stock, b.total() + demand))
    assert (r.on_hand_finished >= 0).all()


@FAST
@given(qty((F,), 300), qty((F, A), 40), qty((F, A), 40), qty((F, A), 40), qty((F,), 300),
       arrays(np.float64, (F, 3), elements=st.floats(0.01, 1)))
def test_settle_conserves_with_any_fate_mix(stock, ot, ca, lu, demand, split):
    for x in (ot, ca, lu):
        x[:, -1] = 0
    release = torch.randint(-3, 6, (F, A)).to(torch.float64)
    split_t = torch.tensor(split / split.sum(axis=1, keepdims=True))
    b = _backlog(ot, ca, lu, release)
    r = settle_balance(stock, b, demand, split_t, torch.tensor([3.0, 5.0], dtype=torch.float64),
                       torch.tensor([0.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(b.total() + demand - r.shipped - r.cancelled, r.backlog.total())
    assert (r.shipped <= stock + 1e-9).all() and (r.on_hand_finished >= -1e-9).all()
    for part in (r.backlog.on_time, r.backlog.cancel, r.backlog.lump):
        assert (part >= -1e-9).all()


def test_oldest_lot_ships_first_and_lumps_wait():
    on_time = torch.zeros(F, A, dtype=torch.float64)
    on_time[0, 1], on_time[0, 5] = 10, 10             # A: a newer and an older lot
    lump = torch.zeros(F, A, dtype=torch.float64)
    lump[1, 3] = 20                                   # B: lump released in 4 weeks
    release = torch.zeros(F, A, dtype=torch.float64)
    release[1, 3] = 4
    b = _backlog(on_time=on_time, lump=lump, release=release)
    r = settle_balance(torch.tensor([12.0, 50.0], dtype=torch.float64), b,
                       torch.zeros(F, dtype=torch.float64), ON_TIME, FAR, PATIENT)
    assert r.backlog.on_time[0, 6] == 0 and r.backlog.on_time[0, 2] == 8     # older shipped first
    assert r.shipped[1] == 0 and r.backlog.lump[1, 4] == 20                   # lump not yet due


def test_lump_released_on_its_week_and_cancel_patience():
    lump = torch.zeros(F, A, dtype=torch.float64)
    lump[1, 3] = 20
    release = torch.zeros(F, A, dtype=torch.float64)
    release[1, 3] = 1                                 # due this week after ageing
    r = settle_balance(torch.tensor([0.0, 50.0], dtype=torch.float64), _backlog(lump=lump, release=release),
                       torch.tensor([7.0, 0.0], dtype=torch.float64),
                       torch.tensor([[0.0, 1, 0], [1, 0, 0]], dtype=torch.float64), FAR,
                       torch.tensor([0.0, 2.0], dtype=torch.float64))
    assert r.released_lump[1] == 20 and r.shipped[1] == 20
    assert r.cancelled[0] == 7 and r.backlog.total()[0] == 0                  # patience 0: walks away


def test_ageing_past_the_tracked_range_raises():
    old = torch.zeros(F, A, dtype=torch.float64)
    old[0, -1] = 1
    with pytest.raises(BookkeepingError, match="max_age"):
        age_backlog(_backlog(on_time=old))


# --------------------------------------------------------------------------- whole week

def _week_inputs(net, rng, batch=()):
    def t(x):
        return torch.tensor(x, dtype=torch.float64)
    made = net.is_make.numpy()
    started = t(rng.integers(0, 40, (*batch, N)) * made)
    ordered = t(rng.integers(0, 300, (*batch, N)) * ~made)
    split = rng.random((*batch, F, 3))
    return WeekInputs(
        started=started, yield_frac=t(rng.uniform(0.9, 1.0, (*batch, N))),
        wip_lead=t(rng.integers(1, L + 1, (*batch, N))), ordered=ordered,
        fill_ratio=t(rng.uniform(0.5, 1.0, (*batch, N))), order_lead=t(rng.integers(1, L + 1, (*batch, N))),
        expedite_moves=torch.zeros(*batch, N, L, dtype=torch.float64),
        demand=t(rng.integers(0, 200, (*batch, F))), fate_split=t(split / split.sum(-1, keepdims=True)),
        lump_release_in=t(rng.integers(2, 13, (*batch, F))), patience=t([0, 2]))


def _state(rng, batch=()):
    return WMState(on_hand=torch.tensor(rng.integers(200, 2000, (*batch, N)), dtype=torch.float64),
                   pipeline=torch.tensor(rng.integers(0, 100, (*batch, N, L)), dtype=torch.float64),
                   backlog=Backlog.empty(batch, F, A))


@pytest.mark.parametrize("seed", range(5))
def test_eight_week_rollout_conserves_and_stays_non_negative(net, seed):
    rng = np.random.default_rng(seed)
    state = _state(rng)
    for _ in range(8):
        before = state
        state, flows = bookkeeping_step(state, _week_inputs(net, rng), net)
        torch.testing.assert_close(before.on_hand + flows.receipts + flows.produced - flows.consumed - flows.shipped,
                                   state.on_hand)
        assert (state.on_hand >= -1e-9).all() and (state.pipeline >= -1e-9).all()


def test_batched_step_equals_one_by_one(net):
    rng = np.random.default_rng(7)
    state, x = _state(rng, (3, 4)), _week_inputs(net, rng, (3, 4))
    batched, _ = bookkeeping_step(state, x, net)
    for i in range(3):
        for j in range(4):
            one_state = WMState(state.on_hand[i, j], state.pipeline[i, j],
                                Backlog(*(getattr(state.backlog, f)[i, j] for f in
                                          ("on_time", "cancel", "lump", "release_in"))))
            one_x = WeekInputs(**{k: (v[i, j] if isinstance(v, torch.Tensor) and v.shape[:2] == (3, 4) else v)
                                  for k, v in x.__dict__.items()})
            single, _ = bookkeeping_step(one_state, one_x, net)
            torch.testing.assert_close(single.on_hand, batched.on_hand[i, j])
            torch.testing.assert_close(single.pipeline, batched.pipeline[i, j])


def test_float32_step_runs(net):
    rng = np.random.default_rng(3)
    s, x = _state(rng), _week_inputs(net, rng)
    s32 = WMState(s.on_hand.float(), s.pipeline.float(), Backlog.empty((), F, A, torch.float32))
    x32 = WeekInputs(**{k: (v.float() if isinstance(v, torch.Tensor) else v) for k, v in x.__dict__.items()})
    out, _ = bookkeeping_step(s32, x32, net.to(torch.float32))
    assert out.on_hand.dtype == torch.float32 and (out.on_hand >= -1e-3).all()
