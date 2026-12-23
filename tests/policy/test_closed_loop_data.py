"""E1 checks on a generated dataset (data_large/seed_3); skipped when the data is not present."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_large" / "seed_3"
WORLD = ROOT / "artifacts" / "outlook_6g_pretrain"
pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data_large/seed_3 not generated")
T0 = 100


@pytest.fixture(scope="module")
def setup():
    from hgwm.datagen.calibration import load_calibration
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.policy_run import base_run, seed_context
    from hgwm.graph.schema import load_schema
    from hgwm.transition.history import HistoryWorld, customer_patience

    cfg = load_generator_config(ROOT / "config" / "data_gen_large.yaml")
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    ctx = seed_context(cfg, calib, 3)
    base = base_run(ctx, [T0, T0 + 1], last_week=T0 + 14)
    schema = load_schema(ROOT / "config" / "network.yaml")
    world = HistoryWorld.load(ROOT, "seed_3", schema, customer_patience(ROOT / "config" / "data_gen_large.yaml"),
                              "data_large")
    return ctx, base, world, schema


def test_base_run_matches_the_data(setup):
    """The saved start state is the state that produced the data."""
    ctx, base, world, _ = setup
    snap = base.snapshots[T0]
    inv = world.ds.table("tx_inventory")
    inv = inv[inv["week"] == T0].set_index("sku")["on_hand"]
    assert all(snap.on_hand[s] == inv[s] for s in ctx.net.skus)


def test_first_week_orders_and_plans_match_the_generator(setup):
    """From the same start, the model-side planner decides what the generator decides."""
    from hgwm.datagen.policy_rules import PolicyRule
    from hgwm.datagen.policy_run import run_policy
    from hgwm.policy.closed_loop import model_policy_run
    from hgwm.transition.week_operators import RuleOperators

    ctx, base, world, _ = setup
    for rule in (PolicyRule(), PolicyRule("P35", 0.5, 0.5, 4, "cover", 0.0, "proportional")):
        gen, _ = run_policy(ctx, base.snapshots[T0], T0, 2, rule, base)
        pctx = replace(ctx, policy=replace(rule, anchor_week=T0 + 1))
        exo = {w: world.exogenous(w) for w in (T0 + 1, T0 + 2)}
        ops = RuleOperators(world.rc, world.constant_yield(182))
        rows = model_policy_run(world.state_at(T0, known_only=True), lambda m, g: ops, 1, 1, pctx, base,
                                base.snapshots[T0], exo, world.rc, 2, "seed_3", plan_columns=False)
        g = pd.DataFrame(gen).query("week == @T0 + 1").set_index("sku")
        m = pd.DataFrame(rows).query("week == @T0 + 1").set_index("sku")
        assert np.allclose(g.loc[m.index, "ordered"], m["ordered"]), rule.policy_id
        assert g["ordered"].sum() > 0


@pytest.mark.skipif(not (WORLD / "scaler_world.json").exists(), reason="world model not trained")
def test_plan_columns_equal_the_logged_ones_on_the_true_state(setup):
    """The planner's plan-of-record columns, built on the true state, equal the training inputs."""
    from hgwm.datagen.policy_rules import PolicyRule
    from hgwm.datagen.por import demand_plan, project_supply
    from hgwm.encoder.normalize import FeatureScaler
    from hgwm.graph.schema import NS, RES
    from hgwm.operators.conditions import ConditionScaler
    from hgwm.policy.planner import ModelPlanner, _empty_overrides
    from hgwm.transition.week_operators import operator_context
    from hgwm.transition.world_inputs import WorldInputs

    ctx, base, world, schema = setup
    inputs = WorldInputs.build(world.rc, operator_context(world.rc), world.ds, world.tensors, schema,
                               FeatureScaler.load(WORLD / "scaler_world.json"),
                               ConditionScaler.load(WORLD / "condition_scaler.json"))
    t = T0 + 1
    sim = base.snapshots[t]
    pctx = replace(ctx, policy=PolicyRule())
    planner = ModelPlanner(pctx, base, world.net, world.net.lines, sim, 1)
    por = project_supply(sim, t, pctx, demand_plan(pctx, t, sim), pctx.cfg.planning.por_horizon_weeks)
    cols = _empty_overrides(1, world.net.n, len(world.net.lines))
    planner._fill(cols, 0, sim, por, t)
    pos = int(np.flatnonzero(inputs.weeks == t)[0])
    for typ, by_col in cols.items():
        for c, v in by_col.items():
            if c == "safety_stock":
                logged = world.tensors.x[NS][world.tensors.week_position(t), :, list(world.tensors.feature_names[NS]).index(c)]
            else:
                logged = inputs.plan_rows[typ][pos, :, inputs.columns[typ].index(c)]
            assert np.allclose(v[0], logged, atol=0.011), (typ, c)


def test_scaled_order_size_keeps_todays_eoq_for_the_supplier(setup):
    """Order size x2 doubles the EOQ part of the order, but the supplier still judges the order
    against today's EOQ, so big orders keep their higher chance of running late."""
    from hgwm.datagen.policy_rules import PolicyRule
    from hgwm.datagen.supply import order_quantities

    ctx, base, _, _ = setup
    state = base.snapshots[T0]
    big = replace(ctx, policy=PolicyRule("X", order_size_mult=2.0, anchor_week=T0))
    today = order_quantities(state, T0, ctx)
    doubled = order_quantities(state, T0, big)
    assert today and today.keys() == doubled.keys()
    for s, (qty, _, usual) in doubled.items():
        assert usual == today[s][2]                                   # supplier's reference unchanged
        assert qty >= today[s][0]                                     # the order itself grows
    assert sum(q for q, _, _ in doubled.values()) > sum(q for q, _, _ in today.values())


def test_generator_in_transit_is_defined_as_in_history(setup):
    from hgwm.datagen.policy_run import _in_transit

    ctx, base, world, _ = setup
    actual, _ = world.actual(T0)
    mine = _in_transit(base.snapshots[T0])
    for i, s in enumerate(world.net.skus):
        assert mine.get(s, 0.0) == pytest.approx(float(actual.pipeline[i].sum()))


def test_p00_on_the_true_state_decides_as_the_log(setup):
    """The P00 test on one week: only the order timing (planned vs actual use) may differ."""
    from hgwm.policy.decision_check import EXPEDITE_KNOWN, ORDER, check_week

    ctx, base, world, _ = setup
    po, ex = world.ds.table("tx_purchase_orders"), world.ds.table("tx_expedites")
    t = T0 + 1
    orders = {r.sku: int(r.qty_ordered) for r in po[po["week_placed"] == t].itertuples()}
    exps = {r.po_id: 1 for r in ex[(ex["week"] == t) & (ex["source"] == "planner")].itertuples()}
    rows = check_week(ctx, base, world, orders, exps, t)
    assert {r["decision"] for r in rows} >= {"production plan", "order", "order (actual use known)"}
    assert [r for r in rows if not r["match"] and r["decision"] not in (ORDER, EXPEDITE_KNOWN)] == []


def test_fixed_decisions_reproduce_the_policy_run(setup):
    """The generator given a run's own decisions repeats it exactly; new luck changes the outcome only."""
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.fixed_run import decisions_of, run_fixed
    from hgwm.datagen.policy_rules import PolicyRule
    from hgwm.datagen.policy_run import run_policy
    from hgwm.policy.luck_floor import redraw_luck

    ctx, base, _, _ = setup
    cols = ["week", "sku", "on_hand", "backlog", "started", "receipts", "in_transit"]
    for rule in (PolicyRule(), PolicyRule("P35", 0.5, 0.5, 4, "cover", 0.0, "proportional")):
        rows, _ = run_policy(ctx, base.snapshots[T0], T0, 13, rule, base)
        assert sum(len(r["expedited_placed"]) for r in rows) > 0
        same = pd.DataFrame(run_fixed(ctx, base.snapshots[T0], T0, 13, rule, base, decisions_of(rows)))
        pd.testing.assert_frame_equal(same[cols], pd.DataFrame(rows)[cols])
    cfg = load_generator_config(ROOT / "config" / "data_gen_large.yaml")
    other = pd.DataFrame(run_fixed(redraw_luck(ctx, cfg, T0, 0, 3), base.snapshots[T0], T0, 13, rule, base,
                                   decisions_of(rows)))
    assert not np.allclose(other["on_hand"], same["on_hand"]) and (other[["on_hand", "backlog"]] >= 0).all().all()
