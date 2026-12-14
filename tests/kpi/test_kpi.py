"""KPI layer: hand-computed values on tiny fixtures + acceptance checks on the reference seed."""
from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import KpiSettings, backlog_age
from hgwm.kpi.demand import demand_summary, demand_weekly
from hgwm.kpi.inventory import inventory_weekly
from hgwm.kpi.production import line_summary, line_weekly, production_summary, production_weekly
from hgwm.kpi.report import compute_kpis, headline, save_kpis
from hgwm.kpi.service import service_summary, service_weekly
from hgwm.kpi.supply import open_po_exposure, purchase_orders, supplier_summary, supplier_weekly


def _ds(**tables) -> PilotDataset:
    return PilotDataset(root=Path("."), tables=MappingProxyType(tables))


WEEKS = [1, 2]
INV = pd.DataFrame({"week": [1, 2, 1, 2], "sku": ["A", "A", "D", "D"],
                    "on_hand": [10, 0, 500, 100], "backlog": [0, 5, 0, 0]})


def test_backlog_age_fifo():
    oldest, mean = backlog_age([1, 2, 3, 4], 0, added=[4, 2, 0, 0], removed=[0, 3, 2, 1])
    # wk1: {1:4}; wk2: +{2:2} -3 -> {1:1, 2:2}; wk3: -2 -> {2:1}; wk4: -1 -> {}
    assert oldest.tolist() == [0, 1, 1, 0]
    assert mean[1] == pytest.approx((1 * 1 + 0 * 2) / 3)


def test_demand_accuracy_bias_by_hand():
    ds = _ds(tx_inventory=INV, tx_demand=pd.DataFrame(
        {"week": WEEKS, "sku": ["A", "A"], "forecast": [10, 20], "actual": [8, 25]}))
    s = demand_summary(demand_weekly(ds), ["sku"]).iloc[0]
    assert s["forecast_accuracy"] == pytest.approx(1 - 7 / 33)
    assert s["forecast_bias"] == pytest.approx(30 / 33)
    assert s["missed_demand"] == 5                       # backlog rose 0 -> 5 (no tx_backlog)


def test_service_by_hand():
    backlog = pd.DataFrame({"week": WEEKS, "sku": ["A", "A"], "demand": [100, 50], "shipped": [90, 55],
                            "new_backlog": [10, 0], "cancelled": [0, 4], "released_lump": [0, 0],
                            "open_total": [10, 1]})
    ds = _ds(tx_inventory=INV, tx_backlog=backlog)
    s = service_summary(service_weekly(ds), ["sku"]).iloc[0]
    assert s["fill_rate"] == pytest.approx(1 - 10 / 150)
    assert s["service_level"] == pytest.approx(0.5)
    assert s["lost_sales_rate"] == pytest.approx(4 / 150)
    assert s["backorder_rate"] == pytest.approx(6 / 150)


def test_production_plan_vs_actual_by_hand():
    prod = pd.DataFrame({"week": [0, 1, 2], "sku": ["A"] * 3, "line": ["L1"] * 3, "plan": [50, 100, 80],
                         "actual": [45, 90, 80], "yield": [0.9, 0.9, 1.0]})
    cap = pd.DataFrame({"week": WEEKS, "line": ["L1", "L1"], "nominal_capacity": [100, 100],
                        "used": [100, 80], "available_capacity": [100, 50]})
    ds = _ds(tx_inventory=INV, tx_production=prod, tx_capacity=cap)
    weekly = production_weekly(ds)
    assert weekly["week"].tolist() == [1, 2]                       # opening row (week 0) dropped
    s = production_summary(weekly, ["sku"]).iloc[0]
    assert s["plan_attainment"] == pytest.approx(170 / 180) and s["plan_gap"] == 10
    assert s["scrap"] == 10                                         # started 100 (= 90 / 0.9), good 90
    lines = line_weekly(ds, KpiSettings(bottleneck_utilization=0.9))
    assert lines["utilization_available"].tolist() == [1.0, 1.6]
    assert lines["bottleneck"].tolist() == [True, True] and lines["outage"].tolist() == [False, True]
    ls = line_summary(lines, ["line"]).iloc[0]
    assert ls["utilization_nominal"] == pytest.approx(180 / 200)


def _supply_ds():
    po = pd.DataFrame({"week_placed": [1, 1, 2], "sku": ["D", "D", "D"], "supplier": ["S4"] * 3,
                       "qty_ordered": [100, 50, 80], "promised_week": [3, 3, 4], "po_id": ["p1", "p2", "p3"]})
    gr = pd.DataFrame({"week_received": [3, 4], "sku": ["D", "D"], "supplier": ["S4", "S4"],
                       "qty_ordered": [100, 50], "qty_received": [100, 40], "promised_week": [3, 3],
                       "actual_week": [3, 4], "otif_flag": [1, 0], "po_id": ["p1", "p2"]})
    inv = pd.DataFrame({"week": [1, 2, 3, 4], "sku": ["D"] * 4, "on_hand": [0] * 4, "backlog": [0] * 4})
    skus = pd.DataFrame({"sku": ["D"], "unit_cost": [10.0]})
    sup = pd.DataFrame({"supplier": ["S4"], "nominal_lt_wk": [2]})
    return _ds(tx_inventory=inv, tx_purchase_orders=po, tx_goods_receipts=gr, mdm_skus=skus, mdm_suppliers=sup)


def test_supplier_otif_and_exposure_by_hand():
    ds = _supply_ds()
    po = purchase_orders(ds).set_index("po_id")
    assert po.loc["p1", "otif"] and not po.loc["p2", "on_time"] and not po.loc["p2", "in_full"]
    assert po.loc["p1", "within_master_lt"] and not po.loc["p2", "within_master_lt"]   # 2 vs 3 weeks
    s = supplier_summary(supplier_weekly(ds), ["supplier"]).iloc[0]
    assert s["otif_rate"] == 0.5 and s["fill_rate"] == pytest.approx(140 / 150)
    assert s["avg_cycle_time_wk"] == pytest.approx(2.5)
    exp = open_po_exposure(ds).set_index("week")["open_po_value"]
    assert exp.to_dict() == {1: 1500.0, 2: 2300.0, 3: 1300.0, 4: 800.0}   # p3 never received


def test_inventory_excess_and_cover_by_hand():
    ledger = pd.DataFrame({"week": WEEKS * 2, "sku": ["A", "A", "D", "D"], "opening": 0, "receipts": 0,
                           "produced": 0, "consumed": [0, 0, 100, 100], "shipped": [10, 10, 0, 0], "closing": 0})
    skus = pd.DataFrame({"sku": ["A", "D"], "unit_cost": [5.0, 1.0]})
    policy = pd.DataFrame({"sku": ["A", "D"], "safety_stock": [20, 100]})
    ds = _ds(tx_inventory=INV, tx_ledger=ledger, mdm_skus=skus, mdm_inventory_policy=policy)
    w = inventory_weekly(ds, KpiSettings(excess_factor=1.5, usage_window_weeks=2)).set_index(["week", "sku"])
    assert w.loc[(1, "D"), "excess_qty"] == 500 - 1.5 * (100 + 100)
    assert w.loc[(1, "D"), "cover_weeks"] == 5
    assert w.loc[(2, "A"), "stockout"] and w.loc[(1, "A"), "below_safety_stock"]
    assert w.loc[(1, "A"), "value"] == 50


# --------------------------------------------------------------------------- reference seed

@pytest.fixture(scope="module")
def seed_report(seed_ds):
    return compute_kpis(seed_ds)


def test_reproduces_generator_targets(seed_report, seed_ds):
    h = headline(seed_report)
    assert abs(h["accuracy_A"] - 0.60) < 0.06 and abs(h["accuracy_B"] - 0.60) < 0.06
    assert h["bias_A"] <= 1.0 < h["bias_B"]
    b = seed_ds.table("tx_backlog")
    assert h["fill_rate"] == pytest.approx(1 - b["new_backlog"].sum() / b["demand"].sum())
    assert 0.10 < h["excess_share"] < 0.40


def test_otif_dips_in_unreliable_window(seed_report):
    w = seed_report.weekly["supplier"]
    s5 = w[w["supplier"] == "S5"]
    inside = s5[s5["week"].between(32, 44)]                 # receipts of orders placed in weeks 30-40
    outside = s5[~s5["week"].between(28, 50)]
    rate = lambda g: g["otif"].sum() / g["orders_received"].sum()   # noqa: E731
    assert rate(inside) < rate(outside) - 0.15


def test_s4_otif_dips_for_orders_placed_in_its_bad_windows(seed_ds):
    po = purchase_orders(seed_ds)
    s4 = po[po["supplier"] == "S4"]
    before = s4[s4["week_placed"].between(100, 129)]["otif"].mean()
    unreliable = s4[s4["week_placed"].between(130, 140)]["otif"].mean()     # OTIF ~65% event
    drift = s4[s4["week_placed"].between(150, 185)]["otif"].mean()          # +2 wk drift event
    assert unreliable < before - 0.3 and drift < before - 0.3


def test_line_busier_and_cover_lower_in_unannounced_spike(seed_report):
    line = seed_report.weekly["line"]
    l1 = line[line["line"] == "Line1"]
    inv = seed_report.weekly["inventory"]
    fg = inv[inv["sku"].isin(["A", "B"])]
    window = (180, 184)                                    # seed 0: A & B +20%, not announced
    assert l1[l1["week"].between(*window)]["utilization_available"].mean() > \
        l1["utilization_available"].mean() + 0.15
    assert fg[fg["week"].between(*window)]["cover_weeks"].mean() < fg["cover_weeks"].mean()


def test_delay_rises_in_drift_window(seed_report):
    w = seed_report.weekly["supplier"]
    s4 = w[w["supplier"] == "S4"]
    delay = lambda g: g["delay_vs_quote_sum"].sum() / g["orders_received"].sum()   # noqa: E731
    assert delay(s4[s4["week"].between(160, 195)]) > delay(s4[s4["week"] < 140]) + 0.3


def test_lumps_released_at_quarter_ends(seed_report, seed_ds):
    s = seed_report.weekly["service"]
    cal = seed_ds.table("calendar")
    last_of_quarter = set(cal.groupby(["fiscal_year", "fiscal_quarter"])["week"].max())
    released = s[s["released_lump"] > 0]
    assert len(released) > 0 and set(released["week"]) <= last_of_quarter


def test_summaries_and_save(seed_report, tmp_path):
    q = seed_report.summary["demand_quarter"]
    assert len(q) == 2 * 20                                 # 2 pumps x 20 fiscal quarters
    assert set(seed_report.summary) >= {"line_year", "supplier_total", "inventory_quarter"}
    save_kpis(seed_report, tmp_path)
    assert (tmp_path / "weekly_service.parquet").exists() and (tmp_path / "summary_line_total.csv").exists()


def test_runs_on_old_pilot_data(dataset):
    report = compute_kpis(dataset)
    s = report.summary["service_total"]
    assert s["lost_sales_rate"].isna().all() and s["fill_rate"].between(0.5, 1).all()
    assert np.isfinite(headline(report)["otif"])


# --------------------------------------------------------------------------- plans vs actuals (Phase 0d)

def test_plans_vs_actuals(seed_report, seed_ds):
    from hgwm.kpi.plans import LAGS, MEASURES

    w = seed_report.weekly["plans"]
    assert set(w["measure"]) == set(MEASURES) and set(w["lag"]) == set(LAGS)
    s = seed_report.summary["plans_total"].set_index(["measure", "lag", "sku"])
    demand_acc = seed_report.summary["demand_total"].set_index("sku")["forecast_accuracy"]
    for sku in ("A", "B"):                      # lag-1 DP forecast = tx_demand.forecast
        lag1 = w[(w["measure"] == "demand_forecast") & (w["lag"] == 1) & (w["sku"] == sku)]
        assert len(lag1) == 260                  # week 1 was forecast in week 0
        assert s.loc[("demand_forecast", 1, sku), "accuracy"] == pytest.approx(
            1 - (lag1["planned"] - lag1["actual"]).abs().sum() / lag1["actual"].sum())
        assert abs(s.loc[("demand_forecast", 1, sku), "accuracy"] - demand_acc[sku]) < 0.01
        assert s.loc[("production", 1, sku), "accuracy"] > s.loc[("production", 8, sku), "accuracy"]
    stab = seed_report.summary["plan_stability"]
    assert stab["nervousness"].between(0, 1).all()
    assert set(seed_report.summary["sop_levers"]["lever"]) <= {"reallocate", "expedite", "overtime", "trim", "raise"}


def test_no_plan_kpis_without_a_supply_plan(dataset):
    assert "plans" not in compute_kpis(dataset).weekly
