"""E1/E2 building blocks that need no generated data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hgwm.datagen.policy_rules import PolicyRule, allocation_weights
from hgwm.policy.cost import CostConfig, cost_parts, total_cost
from hgwm.policy.distance import PracticeReference, run_distances
from hgwm.policy.policies import load_policies
from hgwm.policy.scoring import per_start_scores, policy_table, rescale_backlog


@pytest.mark.parametrize("kwargs", [
    {"safety_stock_mult": -1}, {"order_size_mult": 0}, {"review_weeks": 0},
    {"expedite_rule": "always"}, {"expedite_rule": "cover"}, {"allocation_rule": "random"}])
def test_policy_rule_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        PolicyRule(**kwargs)


def test_review_weeks_count_from_the_anchor():
    rule = PolicyRule(review_weeks=4, anchor_week=101)
    assert [t for t in range(101, 114) if rule.orders_this_week(t)] == [101, 105, 109, 113]


def test_allocation_weights():
    plan = {"A": 10, "B": 30, "M": 5}
    logged = {"A": 1.0, "B": 2.0, "M": 3.0}
    fin = frozenset({"A", "B"})
    assert allocation_weights("logged_priority", plan, logged, frozenset(), {}, fin) == logged
    assert allocation_weights("proportional", plan, logged, frozenset(), {}, fin) == {"A": 10, "B": 30, "M": 5}
    w = allocation_weights("tenders_first", plan, logged, frozenset({"A"}), {}, fin)
    assert w["A"] > 1e5 * w["B"] and w["M"] == 5
    w = allocation_weights("oldest_backlog_first", plan, logged, frozenset(), {"A": 3, "B": 0, "M": 9}, fin)
    assert w["A"] / 10 > w["B"] / 30 and w["M"] == 5          # made parts stay proportional


def test_cost_parts():
    rec = pd.DataFrame([{"path": 0, "week": 1, "sku": "A", "on_hand": 52, "backlog": 10, "cancelled": 2,
                         "n_orders": 0, "expedite_cost": 0.0},
                        {"path": 0, "week": 1, "sku": "P", "on_hand": 0, "backlog": 0, "cancelled": 0,
                         "n_orders": 1, "expedite_cost": 600.0}])
    prices = pd.DataFrame({"unit_cost": [100.0, 10.0], "order_cost": [0.0, 250.0]}, index=pd.Index(["A", "P"], name="sku"))
    cc = CostConfig(holding_rate_per_year=0.26, backlog_rate_per_week=0.05, lost_sale_rate=0.5)
    parts = cost_parts(rec, prices, cc).set_index("sku")
    assert parts.loc["A", "holding"] == pytest.approx(52 * 100 * 0.26 / 52)
    assert parts.loc["A", "backlog"] == pytest.approx(10 * 100 * 0.05)
    assert parts.loc["A", "lost_sales"] == pytest.approx(2 * 100 * 0.5)
    assert parts.loc["P", "ordering"] == 250 and parts.loc["P", "expediting"] == 600
    tot = total_cost(rec, prices, cc)
    assert tot["J"].iloc[0] == pytest.approx(26 + 50 + 100 + 250 + 600)
    with pytest.raises(ValueError):
        cost_parts(rec.assign(sku="Z"), prices, cc)


def test_overtime_is_charged_once_per_path():
    rec = pd.DataFrame([{"path": p, "week": 1, "sku": "A", "on_hand": 0, "backlog": 0, "cancelled": 0,
                         "n_orders": 0, "expedite_cost": 0.0} for p in (0, 1)])
    prices = pd.DataFrame({"unit_cost": [100.0], "order_cost": [0.0]}, index=pd.Index(["A"], name="sku"))
    cc = CostConfig(holding_rate_per_year=0.26, overtime_cost_per_unit=150.0)
    ot = pd.DataFrame([{"week": 1, "line": "L1", "overtime_units": 4.0},
                       {"week": 2, "line": "L2", "overtime_units": 2.0}])
    tot = total_cost(rec, prices, cc, overtime=ot)
    assert list(tot["overtime"]) == [900.0, 900.0] and list(tot["J"]) == [900.0, 900.0]
    assert total_cost(rec, prices, cc)["J"].sum() == 0
    assert CostConfig(holding_rate_per_year=0.26).lost_sale_rate > 1     # above the unit cost


def test_end_values_are_saved_but_not_in_j():
    """Purchase spend and the end value of stock and open orders: columns for rescoring, not part of J."""
    def row(path, week, sku, on_hand, ordered, in_transit):
        return {"path": path, "week": week, "sku": sku, "on_hand": on_hand, "backlog": 0, "cancelled": 0,
                "n_orders": int(ordered > 0), "expedite_cost": 0.0, "ordered": ordered, "in_transit": in_transit}
    rec = pd.DataFrame([row(0, 1, "P", 5, 20, 20), row(0, 2, "P", 8, 10, 12), row(0, 2, "A", 3, 0, 1),
                        row(1, 1, "P", 9, 0, 0), row(1, 2, "P", 4, 0, 0), row(1, 2, "A", 0, 0, 0)])
    prices = pd.DataFrame({"unit_cost": [100.0, 10.0], "order_cost": [0.0, 0.0]}, index=pd.Index(["A", "P"], name="sku"))
    cc = CostConfig(holding_rate_per_year=0.0)
    tot = total_cost(rec, prices, cc).set_index("path")
    assert tot.loc[0, "purchase_spend"] == pytest.approx((20 + 10) * 10)          # every week's orders
    assert tot.loc[0, "end_stock_value"] == pytest.approx(8 * 10 + 3 * 100)      # last week only
    assert tot.loc[0, "end_open_order_value"] == pytest.approx(12 * 10 + 1 * 100)
    assert list(tot.loc[1, ["purchase_spend", "end_stock_value", "end_open_order_value"]]) == [0.0, 40.0, 0.0]
    assert (tot["J"] == 0).all()                                                  # not added to J
    bare = rec.drop(columns=["ordered", "in_transit"])
    with pytest.raises(ValueError):
        total_cost(bare, prices, cc, end_values=True)
    assert "purchase_spend" not in total_cost(bare, prices, cc).columns


def _costs(model_j: dict, gen_j: dict) -> pd.DataFrame:
    rows = []
    for model, js in (("m", model_j), ("generator", gen_j)):
        for p, j in js.items():
            rows.append({"dataset": "d", "start": 1, "condition": "normal", "policy": p, "model": model,
                         "path": 0, "J": j, "backlog": 0.1 * j})
    return pd.DataFrame(rows)


def test_scores_perfect_and_reversed():
    gen = {"P1": 100.0, "P2": 200.0, "P3": 300.0}
    s = per_start_scores(policy_table(_costs({"P1": 110.0, "P2": 210.0, "P3": 310.0}, gen))).iloc[0]
    assert s["tau"] == pytest.approx(1.0) and s["regret"] == 0.0
    s = per_start_scores(policy_table(_costs({"P1": 300.0, "P2": 200.0, "P3": 100.0}, gen))).iloc[0]
    assert s["tau"] == pytest.approx(-1.0) and s["regret"] == pytest.approx(2.0)


def test_rescale_backlog_is_linear():
    c = _costs({"P1": 100.0}, {"P1": 100.0})
    r = rescale_backlog(c, 0.10, 0.05)
    assert r["J"].iloc[0] == pytest.approx(100 - 10 + 20)


def test_distance_zero_on_logged_points():
    logged = pd.DataFrame({"sku": ["P"] * 3, "cover": [1.0, 2.0, 3.0], "order_ratio": [0.0, 4.0, 0.0],
                           "open_cover": [2.0, 3.0, 4.0], "expedite": [0.0, 0.0, 1.0]})
    ref = PracticeReference.fit(logged)
    assert np.allclose(ref.distance(logged), 0.0)
    far = logged.assign(cover=[15.0, 15.0, 15.0])
    assert (ref.distance(far) > 1.0).all()
    runs = run_distances(far.assign(dataset="d", start=1, condition="normal", policy="X"), ref)
    assert len(runs) == 1 and runs["distance"].iloc[0] > 1.0


def test_load_policies(tmp_path):
    df = pd.DataFrame([
        {"policy_id": "P00", "safety_stock_mult": 1, "order_size_mult": 1, "review_weeks": 1, "expedite_rule": "logged",
         "expedite_cover_weeks": np.nan, "allocation_rule": "logged_priority", "in_e4": "yes"},
        {"policy_id": "P12", "safety_stock_mult": 1, "order_size_mult": 1, "review_weeks": 2, "expedite_rule": "cover",
         "expedite_cover_weeks": 0, "allocation_rule": "proportional", "in_e4": "no"}])
    path = tmp_path / "p.xlsx"
    df.to_excel(path, sheet_name="Policies", index=False)
    pol = load_policies(path)
    assert list(pol) == ["P00", "P12"]
    assert pol["P00"].expedite_cover_weeks is None and pol["P12"].expedite_cover_weeks == 0.0
    df.assign(policy_id="P00").to_excel(path, sheet_name="Policies", index=False)
    with pytest.raises(ValueError):
        load_policies(path)


def test_closed_loop_error_is_percent_of_truth():
    from hgwm.policy.closed_loop_check import QUANTITIES, compare, error_table, path_summary
    base = {q: 0.0 for q in QUANTITIES}
    rec = pd.DataFrame([{**base, "path": p, "h": 4, "sku": s, "on_hand": v}
                        for p, d in enumerate([(8, 30), (9, 30), (20, 30)]) for s, v in zip("AB", d)])
    truth = pd.DataFrame([{**base, "h": 4, "sku": "A", "on_hand": 10.0}, {**base, "h": 4, "sku": "B", "on_hand": 30.0}])
    sets = {"all": frozenset("AB"), "finished": frozenset("A"), "made": frozenset("A"), "supplied": frozenset("B")}
    rows = compare(path_summary(rec), truth, sets).assign(run="r", model="m")
    e = error_table(rows, (4,)).set_index("quantity")
    assert e.loc["on_hand", "error_pct"] == pytest.approx(100 * 1 / 40)      # median 9 vs 10, 30 vs 30
    assert e.loc["on_hand", "rows"] == 2 and e.loc["backlog", "rows"] == 1
    with pytest.raises(ValueError):
        compare(path_summary(rec), truth[truth["sku"] == "A"], sets)


# --------------------------------------------------------------------------- E1 mean scoring + best possible

def test_mean_and_shortage_scoring():
    import pandas as pd
    from hgwm.policy.closed_loop_check import error_table, path_summary
    rec = pd.DataFrame({"path": range(20), "h": 8, "sku": "FG1", "on_hand": 0.0, "started": 0.0, "receipts": 0.0,
                        "in_transit": 0.0, "backlog": [0.0] * 12 + [40.0] * 4 + [150.0] * 4})
    s = path_summary(rec)
    b = s[s["quantity"] == "backlog"].iloc[0]
    assert b["p50"] == 0 and b["mean"] == pytest.approx(38) and b["p_pos"] == pytest.approx(0.4)
    rows = s[s["quantity"] == "backlog"].assign(truth=50.0, run="closed_loop", model="m")
    e = error_table(rows, [8]).iloc[0]
    assert e["error_pct"] == pytest.approx(100) and e["mean_error_pct"] == pytest.approx(24)
    assert e["shortage_score"] == pytest.approx(0.36)


def test_redraw_luck_keeps_the_past_and_changes_the_future():
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.calibration import load_calibration
    from hgwm.datagen.policy_run import seed_context
    from hgwm.policy.luck_floor import redraw_luck
    root = Path(__file__).resolve().parents[2]
    cfg = load_generator_config(root / "config" / "data_gen_large.yaml")
    calib = load_calibration(root / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    ctx = seed_context(cfg, calib, 3)
    a, b = redraw_luck(ctx, cfg, 100, 0, 3), redraw_luck(ctx, cfg, 100, 1, 3)
    i0 = ctx.tl.index(101)
    s = sorted(ctx.exo.po)[0]
    assert np.array_equal(a.exo.po[s].miss_u[:i0], ctx.exo.po[s].miss_u[:i0])
    assert not np.array_equal(a.exo.po[s].miss_u[i0:], ctx.exo.po[s].miss_u[i0:])
    assert not np.array_equal(a.exo.po[s].miss_u[i0:], b.exo.po[s].miss_u[i0:])
    y = sorted(ctx.exo.yield_)[0]
    assert np.array_equal(a.exo.yield_[y][:i0], ctx.exo.yield_[y][:i0])
    assert np.array_equal(redraw_luck(ctx, cfg, 100, 0, 3).exo.po[s].miss_u, a.exo.po[s].miss_u)
    assert a.exo.demand is ctx.exo.demand and a.exo.otif is ctx.exo.otif


def test_refate_open_orders_keeps_them_open_and_changes_some():
    from hgwm.datagen.calibration import load_calibration
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.policy_run import base_run, seed_context
    from hgwm.policy.luck_floor import po_trace, refate_open_orders
    root = Path(__file__).resolve().parents[2]
    cfg = load_generator_config(root / "config" / "data_gen_large.yaml")
    calib = load_calibration(root / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    ctx, t0 = seed_context(cfg, calib, 3), 100
    start = base_run(ctx, [t0], last_week=t0).snapshots[t0]
    trace = po_trace(cfg, calib, 3)
    changed = 0
    for k in range(5):
        new, n = refate_open_orders(start, trace, t0, ctx, np.random.default_rng(k))
        assert n == len(start.open_pos) > 0
        assert all(po.arrival_week > t0 for po in new.open_pos)
        assert [(p.po_id, p.qty_ordered, p.promised_week) for p in new.open_pos] == \
            [(p.po_id, p.qty_ordered, p.promised_week) for p in start.open_pos]
        changed += sum(a.arrival_week != b.arrival_week or a.qty_to_receive != b.qty_to_receive
                       for a, b in zip(new.open_pos, start.open_pos))
    assert changed > 0


def test_estimated_reliability_reads_the_receipts():
    """More misses in the record -> lower estimate; no record -> the baseline; the future only changes.
    (On the generated data the record barely tracks the hidden reliability, which changes fast.)"""
    import pandas as pd
    from hgwm.datagen.calibration import load_calibration
    from hgwm.datagen.config import load_generator_config
    from hgwm.datagen.policy_run import seed_context
    from hgwm.policy.luck_floor import estimate_reliability, po_trace, with_reliability
    root = Path(__file__).resolve().parents[2]
    cfg = load_generator_config(root / "config" / "data_gen_large.yaml")
    calib = load_calibration(root / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    ctx, trace = seed_context(cfg, calib, 3), po_trace(cfg, calib, 3)
    receipts = pd.read_csv(root / "data_large" / "seed_3" / "tx_goods_receipts.csv")
    t0 = 150
    good = receipts.assign(otif_flag=1)
    bad = receipts.assign(otif_flag=0)
    e_good, e_bad = estimate_reliability(good, trace, ctx, t0), estimate_reliability(bad, trace, ctx, t0)
    seen = set(receipts[(receipts["week_received"] <= t0) & (receipts["week_received"] > t0 - 52)]["supplier"])
    assert seen and all(e_bad[s] < e_good[s] for s in seen)
    assert all(e_bad[s] == e_good[s] == cfg.operations.supplier.otif_baseline for s in set(e_good) - seen)
    none = estimate_reliability(receipts.iloc[:0], trace, ctx, t0)
    assert set(none.values()) == {cfg.operations.supplier.otif_baseline}
    real = estimate_reliability(receipts, trace, ctx, t0)
    assert all(e_bad[s] <= real[s] <= e_good[s] for s in real)
    new = with_reliability(ctx, 100, {s: 0.5 for s in ctx.exo.otif})
    s = sorted(ctx.exo.otif)[0]
    i0 = ctx.tl.index(101)
    assert np.array_equal(new.exo.otif[s][:i0], ctx.exo.otif[s][:i0]) and (new.exo.otif[s][i0:] == 0.5).all()
