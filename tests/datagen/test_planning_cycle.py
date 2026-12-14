"""Phase 0d: the weekly supply plan of record (POR) and the monthly S&OP cycle."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hgwm.datagen.sop import LEVERS


@pytest.fixture(scope="module")
def t(seed_out):
    return seed_out.tables


def test_por_published_every_week_for_13_weeks(t, gen_cfg):
    sp = t["tx_supply_plan"]
    h = gen_cfg.planning.por_horizon_weeks
    assert (sp["target_week"] - sp["week_made"] == sp["lag"]).all()
    per_week = sp.groupby("week_made").size()
    assert per_week.index.min() == 1 and per_week.index.max() == gen_cfg.run.weeks
    assert (per_week == h * 7).all()
    lines = t["tx_supply_plan_lines"]
    assert (lines.groupby("week_made").size() == h * 2).all()


def test_firm_part_of_the_por_is_the_frozen_plan_that_runs(t, gen_cfg):
    sp, alloc = t["tx_supply_plan"], t["tx_allocation"]
    frozen = gen_cfg.operations.frozen_weeks
    line_of = {s: v.source for s, v in gen_cfg.network.skus.items() if v.make_or_buy == "make"}
    firm = sp[sp["sku"].map(line_of).notna()]
    firm = firm[firm["lag"] <= firm["sku"].map(line_of).map(frozen)]
    m = firm.merge(alloc.rename(columns={"week": "target_week"}), on=["target_week", "sku"])
    assert len(m) > 1000
    np.testing.assert_allclose(m["planned_start"], m["requested"])


def test_projected_balance_arithmetic(t):
    sp = t["tx_supply_plan"].sort_values(["week_made", "sku", "lag"])
    inv = t["tx_inventory"].assign(net=lambda d: d["on_hand"] - d["backlog"])
    flow = sp["planned_receipts"] - sp["requirement"]
    opening = sp.merge(inv.rename(columns={"week": "week_made"})[["week_made", "sku", "net"]],
                       on=["week_made", "sku"], how="left")["net"].to_numpy()
    expected = opening + flow.groupby([sp["week_made"], sp["sku"]]).cumsum().to_numpy()
    np.testing.assert_allclose(sp["projected_balance"].to_numpy(), expected, atol=0.05)


def test_planned_load_within_expected_capacity_beyond_the_frozen_window(t):
    lines = t["tx_supply_plan_lines"]
    beyond = lines[lines["lag"] >= 3]
    assert (beyond["planned_load"] <= beyond["planned_capacity"] + 1e-6).all()
    assert (lines["unmet_load"] >= 0).all()


def test_sop_runs_at_month_ends_only(t):
    cal = t["calendar"]
    month_end = set(cal.loc[cal["month"] != cal["month"].shift(-1), "week"])
    cycles = t["tx_sop_cycles"]
    assert set(cycles["cycle_week"]) <= month_end
    assert cycles["cycle_week"].nunique() >= 55                    # ~12 a year for 5 years
    assert (cycles.groupby("cycle_week").size() == 2).all()


def test_consensus_bounded_and_changed_only_by_decisions(t, gen_cfg):
    snaps, dec = t["tx_consensus_snapshots"], t["tx_sop_decisions"]
    assert set(dec["lever"]) <= set(LEVERS)
    max_trim = gen_cfg.sop.trim.max_share
    assert (snaps["consensus"] >= (1 - max_trim) * snaps["unconstrained"] - 0.01).all()
    changed = snaps[(snaps["consensus"] - snaps["unconstrained"]).abs() > 0.01]
    acted = set(zip(dec.loc[dec["lever"].isin(["trim", "raise"]), "cycle_week"],
                    dec.loc[dec["lever"].isin(["trim", "raise"]), "target"]))
    assert set(zip(changed["week_made"], changed["sku"])) <= acted
    trims = dec[dec["lever"] == "trim"].merge(t["tx_sop_cycles"], left_on=["cycle_week", "target"],
                                              right_on=["cycle_week", "sku"])
    assert (trims["shortfall_after"] > 0).all()


def test_consensus_feeds_the_supply_plan(t):
    snaps, sp = t["tx_consensus_snapshots"], t["tx_supply_plan"]
    m = snaps.merge(sp, on=["week_made", "target_week", "sku"])
    assert len(m) > 1000
    np.testing.assert_allclose(m["requirement"], m["consensus"], atol=0.02)


def test_overtime_and_expedite_levers_are_executed(t):
    dec, cap, ex = t["tx_sop_decisions"], t["tx_capacity"], t["tx_expedites"]
    for d in dec[dec["lever"] == "overtime"].itertuples(index=False):
        weeks = cap[(cap["line"] == d.target) & cap["week"].between(d.first_week, d.last_week)]
        assert (weeks["overtime_capacity"] == d.quantity).all()
    sop_ex = ex[ex["source"] == "sop"]
    assert len(sop_ex) == (dec["lever"] == "expedite").sum()
    assert set(ex["source"]) <= {"planner", "sop"}


def test_every_lever_is_used_somewhere(seed0, seed1):
    used = set(pd.concat([seed0.tables["tx_sop_decisions"], seed1.tables["tx_sop_decisions"]])["lever"])
    assert used == set(LEVERS)
