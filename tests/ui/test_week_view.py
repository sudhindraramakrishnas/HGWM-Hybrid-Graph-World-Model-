"""Viewer "Week view" tab: exported plans, position, safety-stock basis and KPI components equal the tables."""
from __future__ import annotations

import math

import numpy as np
import pytest

from hgwm.kpi.report import compute_kpis
from hgwm.ui.export import export_dataset
from hgwm.ui.week_view import week_view

WEEKS = (1, 31, 100, 182, 260)


@pytest.fixture(scope="module")
def view(seed_ds):
    return export_dataset(seed_ds, "seed_0")


@pytest.fixture(scope="module")
def ss_table(seed_ds):
    return seed_ds.table("tx_safety_stock")


# --------------------------------------------------------------------------- generator: tx_safety_stock

def test_safety_stock_table_matches_the_published_weekly_value(seed_ds, ss_table):
    nw = seed_ds.table("gnn_node_week_features").assign(sku=lambda d: d["node_id"].str[3:])
    m = ss_table.merge(nw[["week", "sku", "safety_stock"]], on=["week", "sku"], suffixes=("", "_nw"))
    assert len(m) == len(nw) and (m["safety_stock"] == m["safety_stock_nw"]).all()


def test_safety_stock_follows_its_formula(ss_table):
    base = np.ceil(ss_table["z"] * ss_table["sigma"] * np.sqrt(ss_table["protection_weeks"]))
    assert (np.abs(base - ss_table["base"]) <= 1).all()                        # sigma is rounded to 0.01
    eff = np.ceil(ss_table["base"] * (1 + ss_table["boost"]))
    assert (eff == ss_table["safety_stock"]).all()
    assert set(ss_table["boost"].unique()) <= {0.0, 0.5}
    reviews = sorted(ss_table["review_week"].unique())
    assert np.all(np.diff(reviews) == 13)                                       # quarterly re-sizing


def test_safety_stock_moves_with_forecast_error(ss_table):
    a = ss_table[ss_table["sku"] == "A"]
    assert a["sigma"].nunique() > 10 and a["base"].nunique() > 10


# --------------------------------------------------------------------------- export

def test_week_view_exported_and_finite(view):
    wk = view["wk"]
    assert set(wk) == {"firm", "lineplan", "porders", "ss", "k"}
    n = len(view["weeks"])
    for sku, b in wk["ss"].items():
        assert all(len(v) == n and all(math.isfinite(x) for x in v) for v in b.values()), sku
    assert set(wk["k"]["plan"]) == {"demand_forecast", "consensus_plan", "part_requirement", "production",
                                     "receipts_bought", "receipts_made"}


@pytest.mark.parametrize("week", WEEKS)
def test_plans_equal_the_tables(view, seed_ds, week):
    i = week - 1
    sp = seed_ds.table("tx_supply_plan").query("week_made == @week")
    for r in sp.itertuples(index=False):
        assert view["wk"]["firm"][r.sku][i][r.lag - 1] == pytest.approx(r.firm_receipts, abs=0.05)
    lp = seed_ds.table("tx_supply_plan_lines").query("week_made == @week")
    for r in lp.itertuples(index=False):
        got = view["wk"]["lineplan"][r.line]
        assert (got["load"][i][r.lag - 1], got["cap"][i][r.lag - 1], got["unmet"][i][r.lag - 1]) == \
            pytest.approx((r.planned_load, r.planned_capacity, r.unmet_load), abs=0.05)


def test_consensus_in_force_is_the_pumps_requirement(seed_ds):
    """The page shows por.req as the S&OP consensus: they agree wherever a consensus was published."""
    c = seed_ds.table("tx_consensus_snapshots")
    sp = seed_ds.table("tx_supply_plan")
    m = c.merge(sp, on=["week_made", "target_week", "lag", "sku"])
    assert len(m) == len(c) and np.allclose(m["consensus"], m["requirement"], atol=0.5)


@pytest.mark.parametrize("week", WEEKS)
def test_open_orders_rule_equals_the_pipeline(view, week):
    """The page's open-PO rule (placed <= W, not received by W) reproduces tx_pipeline for bought items."""
    i = week - 1
    for sku, v in view["skus"].items():
        if v["make_or_buy"] != "buy":
            continue
        open_qty = sum(o[6] for o in view["orders"] if o[1] == sku and o[3] <= week and (o[5] is None or o[5] > week))
        assert open_qty == v["series"]["pipeline"][i], (sku, week)


def test_production_orders_equal_the_table(view, seed_ds):
    po = seed_ds.table("tx_production_orders")
    assert len(view["wk"]["porders"]) == len(po)
    assert sum(o[3] for o in view["wk"]["porders"]) == po["plan"].sum()


def test_kpi_components_equal_the_kpi_layer(view, seed_ds):
    w = compute_kpis(seed_ds).weekly
    k = view["wk"]["k"]
    sup = w["supplier"]
    assert sum(sum(s["otif"]) for s in k["sup"].values()) == pytest.approx(sup["otif"].sum())
    assert sum(sum(s["recv"]) for s in k["sup"].values()) == pytest.approx(sup["orders_received"].sum())
    inv = w["inventory"]
    assert sum(sum(s["below"]) for s in k["sku"].values()) == inv["below_safety_stock"].sum()
    line = w["line"]
    for name, s in k["line"].items():
        assert sum(s["outage"]) == line.loc[line["line"] == name, "outage"].sum()
    plans = w["plans"].query("measure == 'demand_forecast' and lag == 4")
    err = (plans["planned"] - plans["actual"]).abs().sum()
    got = k["plan"]["demand_forecast"]["4"]
    assert sum(x for x in got["err"] if x is not None) == pytest.approx(err, abs=1)
    assert 0 < 1 - err / plans["actual"].sum() < 1


def test_without_a_supply_plan_there_is_no_week_view(seed_ds):
    class NoPlan:
        def has(self, name):
            return False
    assert week_view(NoPlan(), [1], 13) is None


def test_old_data_without_the_safety_stock_table(seed_ds):
    from dataclasses import replace
    from types import MappingProxyType
    old = replace(seed_ds, tables=MappingProxyType({k: v for k, v in seed_ds.tables.items() if k != "tx_safety_stock"}))
    out = week_view(old, list(old.weeks), 13)
    assert out is not None and out["ss"] is None and out["porders"]


def test_supply_and_demand_netting_equals_the_por_projected_stock(seed_ds):
    """The S&D table: (on hand + cum supply) - (backlog + cum demand) = POR projected stock; open orders <= supply."""
    sp = seed_ds.table("tx_supply_plan").sort_values(["week_made", "sku", "lag"])
    inv = seed_ds.table("tx_inventory").rename(columns={"week": "week_made"})
    m = sp.merge(inv, on=["week_made", "sku"])
    g = m.groupby(["week_made", "sku"])
    diff = m["on_hand"] - m["backlog"] + g["planned_receipts"].cumsum() - g["requirement"].cumsum()
    assert len(m) == len(sp) and (diff - m["projected_balance"]).abs().max() <= 0.05
    assert (m["firm_receipts"] <= m["planned_receipts"] + 0.05).all()
