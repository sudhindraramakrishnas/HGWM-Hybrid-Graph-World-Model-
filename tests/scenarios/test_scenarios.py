"""Phase 6F.7: what-if scenarios - spec, generator hook, apply_scenario, operator overrides, measures."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hgwm.datagen.events import Event
from hgwm.graph.schema import DEM, NS, RES
from hgwm.scenarios.apply import ScenarioIndex, ScenarioOperators, apply_scenario, delay_open_orders
from hgwm.scenarios.measures import cell_scores, size_ratio
from hgwm.scenarios.spec import (
    supplier_delay,
    Scenario,
    demand_change,
    late_deliveries,
    line_outage,
    supply_short,
)
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.rollout import rollout
from hgwm.transition.rollout_state import expand_state
from hgwm.transition.week_operators import RuleOperators

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "data_gen.yaml"
T0 = 100
TIME_COLUMNS = ("week", "week_made", "week_placed", "start_week", "cycle_week", "week_received")


@pytest.fixture(scope="module")
def world(seed_ds, seed_tensors, schema):
    return HistoryWorld(seed_ds, seed_tensors, schema, customer_patience(CONFIG))


@pytest.fixture(scope="module")
def index(world):
    return ScenarioIndex.from_world(world)


@pytest.fixture(scope="module")
def generator():
    from hgwm.datagen.calibration import load_calibration
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.generate import generate_seed

    cfg = load_generator_config(CONFIG)
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    cache = {}

    def run(seed: int, extra=()):
        key = (seed, extra)
        if key not in cache:
            cache[key] = generate_seed(cfg, calib, seed, extra_events=extra)
        return cache[key]
    return run


def _zero(kind: str, target: str) -> Event:
    return Event(kind, T0 + 1, T0 + 3, (target,), 0.0, "flat", "zero-size", 0)


# --------------------------------------------------------------------------- spec

def test_spec_rejects_changes_at_or_before_the_start():
    with pytest.raises(ValueError, match="not after the start"):
        Scenario("x", T0, (line_outage("Line1", T0, 2, 0.5),))
    with pytest.raises(ValueError, match="not after the start"):     # announced in week T0
        Scenario("x", T0, (line_outage("Line1", T0 + 3, 2, 0.5, announced=3),))
    with pytest.raises(ValueError, match="unsupported"):
        Scenario("x", T0, (Event("freight_surge", T0 + 1, T0 + 2, ("all",), 0.2, "flat", "", 0),))
    with pytest.raises(ValueError):
        line_outage("Line1", T0 + 1, 2, 1.5)
    with pytest.raises(ValueError):
        demand_change(["A"], T0 + 1, 2, 0.0)
    ok = Scenario("x", T0, (line_outage("Line1", T0 + 4, 2, 0.5, announced=3),))
    assert ok.first_week == T0 + 4


def test_unknown_targets_are_rejected(index):
    with pytest.raises(ValueError, match="unknown"):
        index.check_targets(Scenario("x", T0, (line_outage("Line9", T0 + 1, 2, 0.5),)))
    with pytest.raises(ValueError, match="unknown"):
        index.check_targets(Scenario("x", T0, (late_deliveries("S99", T0 + 1, 2, 2),)))


# --------------------------------------------------------------------------- generator hook

def test_zero_size_event_leaves_the_generator_unchanged(generator):
    """Random streams do not shift when an event is added: a zero-size event changes nothing."""
    base = generator(1)
    extra = (_zero("line_outage", "Line2"), _zero("lead_time_drift", "S4"), _zero("demand_spike", "A"),
             _zero("delivery_delay", "S4"))
    scen = generator(1, extra)
    for name, df in base.tables.items():
        if name == "events_ground_truth":
            continue
        pd.testing.assert_frame_equal(df.reset_index(drop=True), scen.tables[name].reset_index(drop=True),
                                      obj=name)


def test_history_is_identical_before_the_event(generator):
    scen_events = (line_outage("Line2", T0 + 1, 2, 0.5),)
    base, scen = generator(1), generator(1, scen_events)
    changed_after = False
    for name, df in base.tables.items():
        col = next((c for c in TIME_COLUMNS if c in df.columns), None)
        if col is None or name == "events_ground_truth":
            continue
        other = scen.tables[name]
        a = df[df[col] <= T0].reset_index(drop=True)
        b = other[other[col] <= T0].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, obj=name)
        if name == "tx_capacity":
            after = (df[df[col] > T0].reset_index(drop=True), other[other[col] > T0].reset_index(drop=True))
            changed_after = not after[0].equals(after[1])
    assert changed_after, "the outage did not change capacity after the start"
    cap = scen.tables["tx_capacity"].set_index(["week", "line"])["available_capacity"]
    base_cap = base.tables["tx_capacity"].set_index(["week", "line"])["available_capacity"]
    assert cap[(T0 + 1, "Line2")] < base_cap[(T0 + 1, "Line2")]


# --------------------------------------------------------------------------- apply_scenario

def _changed(a: torch.Tensor, b: torch.Tensor) -> set[tuple[int, ...]]:
    return {tuple(int(x) for x in ix) for ix in torch.nonzero(a != b)}


def test_apply_changes_only_the_named_inputs_and_weeks(world, index):
    line = "Line2"
    r = index.lines.index(line)
    c = index.columns[RES]
    sc = Scenario("outage", T0, (line_outage(line, T0 + 1, 2, 0.5),))
    assert apply_scenario(world.exogenous(T0 + 3), sc, index) is world.exogenous(T0 + 3)   # after the window
    for w in (T0 + 1, T0 + 2):
        base = world.exogenous(w)
        new = apply_scenario(base, sc, index)
        assert _changed(new.node_rows[RES], base.node_rows[RES]) <= {(r, c["available_capacity"]), (r, c["outage_share"])}
        assert float(new.node_rows[RES][r, c["available_capacity"]]) < float(base.node_rows[RES][r, c["available_capacity"]])
        for t in (NS, DEM):
            assert torch.equal(new.node_rows[t], base.node_rows[t])
        assert torch.equal(new.demand, base.demand)
        known = _changed(new.known_capacity, base.known_capacity)
        assert known == (set() if w == T0 + 1 else {(r,)})     # unannounced: planners learn once it started
    sku = index.finished[0]
    sd = Scenario("spike", T0, (demand_change([sku], T0 + 1, 1, 0.5),))
    base = world.exogenous(T0 + 1)
    new = apply_scenario(base, sd, index)
    assert _changed(new.demand, base.demand) <= {(0,)}
    assert float(new.demand[0]) == pytest.approx(np.rint(float(base.demand[0]) * 1.5))
    assert _changed(new.node_rows[NS], base.node_rows[NS]) <= {(index.skus.index(sku), index.columns[NS]["demand_actual"])}
    assert torch.equal(new.node_rows[RES], base.node_rows[RES])
    assert torch.equal(base.demand, world.exogenous(T0 + 1).demand)                  # input not modified


def test_zero_size_scenario_gives_zero_effect(world, index):
    sc = Scenario("zero", T0, tuple(_zero(k, t) for k, t in
                                    (("line_outage", "Line2"), ("lead_time_drift", "S4"), ("demand_spike", "A"),
                                     ("delivery_delay", "S4"))))
    weeks = range(T0 + 1, T0 + 7)
    exo = {w: world.exogenous(w) for w in weeks}
    zexo = {w: apply_scenario(exo[w], sc, index) for w in weeks}
    for w in weeks:
        for t in exo[w].node_rows:
            assert torch.equal(zexo[w].node_rows[t], exo[w].node_rows[t])
        assert torch.equal(zexo[w].demand, exo[w].demand)
    rule = RuleOperators(world.rc, world.constant_yield(T0))
    start, pol = expand_state(world.state_at(T0, known_only=True), 1), world.schedule(weeks)
    a = rollout(start, pol, exo, rule, world.rc, len(weeks)).series(world.rc)
    b = rollout(start, pol, zexo, ScenarioOperators(rule, sc, index), world.rc, len(weeks)).series(world.rc)
    for q in a:
        assert torch.equal(a[q], b[q]), q


def test_late_and_short_deliveries_override_only_the_window(world, index):
    sup = next(s for s in index.supplier_of if s is not None)
    rows = torch.tensor([s == sup for s in index.supplier_of])
    sc = Scenario("late", T0, (late_deliveries(sup, T0 + 1, 2, 3), supply_short(sup, T0 + 2, 1, 0.4)))
    rule = RuleOperators(world.rc, world.constant_yield(T0))
    wrapped = ScenarioOperators(rule, sc, index)
    state = expand_state(world.state_at(T0, known_only=True), 1)
    for w, extra, cap in ((T0 + 1, 3.0, 1.0), (T0 + 2, 3.0, 0.4), (T0 + 3, 0.0, 1.0)):
        st = replace(state, week=w - 1)
        acts, exo = world.schedule([w])(st, w), world.exogenous(w)
        avail = st.wm.on_hand + st.wm.pipeline[..., 0]
        base, new = rule(st, acts, exo, avail), wrapped(st, acts, exo, avail)
        exp_lead = torch.where(rows, (base.order_lead + extra).clamp(1, st.wm.horizon), base.order_lead)
        assert torch.allclose(new.order_lead, exp_lead)
        assert torch.allclose(new.fill, torch.where(rows, base.fill * cap, base.fill))
        assert torch.equal(new.started, base.started)


# --------------------------------------------------------------------------- measures

def _frame(gen, model, spread=1.0):
    n = len(gen)
    return pd.DataFrame({"dataset": "d", "scenario": "s", "start": 1, "quantity": "q", "h": np.arange(n) + 1,
                         "gen_effect": gen,
                         "mean": model, "p10": np.asarray(model) - spread, "p90": np.asarray(model) + spread,
                         "base_actual": 100.0})


def test_measures_score_right_and_wrong_effects():
    gen = np.array([-50.0, -30.0, 10.0, 0.0])
    right = cell_scores(_frame(gen, gen))
    assert right["cells"] == 3 and right["direction"] == 1.0 and right["band"] == 1.0
    assert right["slope"] == pytest.approx(1.0)
    assert size_ratio(_frame(gen, gen)) == pytest.approx(1.0)
    wrong = cell_scores(_frame(gen, -gen))
    assert wrong["direction"] == 0.0 and wrong["slope"] == pytest.approx(-1.0)
    assert size_ratio(_frame(gen, 2 * gen)) == pytest.approx(2.0)


# --------------------------------------------------------------------------- 6F.7b supplier delay

DELAY_WEEKS, DELAY_K = 4, 2


def test_supplier_delay_generator_moves_only_deliveries_due_in_the_window(generator):
    base = generator(1)
    scen = generator(1, (supplier_delay("S4", T0 + 1, DELAY_WEEKS, DELAY_K),))
    for name, df in base.tables.items():                         # history identical before the window
        col = next((c for c in TIME_COLUMNS if c in df.columns), None)
        if col is None or name == "events_ground_truth":
            continue
        other = scen.tables[name]
        pd.testing.assert_frame_equal(df[df[col] <= T0].reset_index(drop=True),
                                      other[other[col] <= T0].reset_index(drop=True), obj=name)
    gb = base.tables["tx_goods_receipts"].set_index("po_id")
    gs = scen.tables["tx_goods_receipts"].set_index("po_id")
    expedited = set(base.tables["tx_expedites"]["po_id"]) | set(scen.tables["tx_expedites"]["po_id"])
    po = base.tables["tx_purchase_orders"]
    placed = po[(po["week_placed"] <= T0)].set_index("po_id")      # open at the start or earlier
    moved = 0
    for pid, r in placed.iterrows():
        if pid not in gb.index or pid not in gs.index or pid in expedited:
            continue
        a_base, a_scen = int(gb.at[pid, "actual_week"]), int(gs.at[pid, "actual_week"])
        due = r["supplier"] == "S4" and T0 + 1 <= a_base <= T0 + DELAY_WEEKS
        if due:
            assert a_scen == max(a_base, int(r["promised_week"])) + DELAY_K, pid
            moved += 1
        else:
            assert a_scen == a_base, pid
    assert moved > 0, "no open S4 order was due in the window"


def test_delay_open_orders_keeps_quantities_and_moves_only_due_orders(world, index):
    sup = "S4"
    sc = Scenario("delay", T0, (supplier_delay(sup, T0 + 1, DELAY_WEEKS, DELAY_K),))
    start = expand_state(world.state_at(T0, known_only=True), 3)
    new = delay_open_orders(start, sc, index)
    b, n = start.book, new.book
    for f in ("qty", "delivered", "promised", "exists"):
        assert torch.equal(getattr(b, f), getattr(n, f)), f
    rows = torch.tensor([s == sup for s in index.supplier_of]).view(-1, 1)
    due = b.open_at(T0) & rows & (b.arrival >= T0 + 1) & (b.arrival <= T0 + DELAY_WEEKS)
    assert bool(due.any()), "no open S4 order due in the window"
    expected = torch.where(due, torch.maximum(b.arrival, b.promised) + DELAY_K, b.arrival)
    assert torch.equal(n.arrival, expected)
    assert torch.allclose(new.wm.pipeline.sum(-1), start.wm.pipeline.sum(-1))      # in transit kept
    assert torch.equal(new.wm.on_hand, start.wm.on_hand)


def test_supplier_delay_on_new_orders_only_when_due_in_the_window(world, index):
    sup = "S4"
    sc = Scenario("delay", T0, (supplier_delay(sup, T0 + 1, 20, DELAY_K),))
    rule = RuleOperators(world.rc, world.constant_yield(T0))
    wrapped = ScenarioOperators(rule, sc, index)
    rows = torch.tensor([s == sup for s in index.supplier_of])
    state = expand_state(world.state_at(T0, known_only=True), 1)
    for w in (T0 + 1, T0 + 30):                                   # inside / long after the window
        st = replace(state, week=w - 1)
        acts, exo = world.schedule([w])(st, w), world.exogenous(w)
        avail = st.wm.on_hand + st.wm.pipeline[..., 0]
        base, new = rule(st, acts, exo, avail), wrapped(st, acts, exo, avail)
        due = rows & (w + base.order_lead >= T0 + 1) & (w + base.order_lead <= T0 + 20)
        assert torch.equal(new.order_lead, torch.where(due, base.order_lead + DELAY_K, base.order_lead))
        assert bool(due.any()) == (w == T0 + 1)
