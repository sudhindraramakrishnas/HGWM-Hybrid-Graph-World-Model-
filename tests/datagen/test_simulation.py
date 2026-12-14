"""Simulation invariants and Phase 0 / 0b acceptance checks on generated seeds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hgwm.datagen.generate import generate_seed
from hgwm.datagen.simulate import ConservationError, _ledger


# --------------------------------------------------------------------------- structure

def test_row_counts_match_config(seed_out, gen_cfg):
    t, weeks = seed_out.tables, gen_cfg.run.weeks
    n_skus, n_fg = len(gen_cfg.network.skus), len(gen_cfg.network.finished)
    assert len(t["tx_inventory"]) == weeks * n_skus
    assert len(t["tx_demand"]) == weeks * n_fg
    assert len(t["tx_backlog"]) == weeks * n_fg
    assert len(t["tx_capacity"]) == weeks * len(gen_cfg.network.lines)
    assert len(t["tx_supplier_performance"]) == weeks * len(gen_cfg.network.supplier_names())
    assert sorted(t["tx_inventory"]["week"].unique()) == list(range(1, weeks + 1))


def test_same_seed_is_identical(gen_cfg, calib, seed1):
    again = generate_seed(gen_cfg, calib, 1)
    for name, df in seed1.tables.items():
        pd.testing.assert_frame_equal(df, again.tables[name], check_dtype=False)


# --------------------------------------------------------------------------- conservation

def test_ledger_conserves_and_matches_inventory(seed_out):
    led = seed_out.tables["tx_ledger"]
    assert (led.opening + led.receipts + led.produced - led.consumed - led.shipped == led.closing).all()
    assert (led.closing >= 0).all()
    inv = seed_out.tables["tx_inventory"].merge(led, on=["week", "sku"])
    assert (inv.on_hand == inv.closing).all()
    for _, g in led.sort_values("week").groupby("sku"):
        assert (g.opening.to_numpy()[1:] == g.closing.to_numpy()[:-1]).all()


def test_backlog_ledger_conserves_and_matches_inventory(seed_out):
    bl = seed_out.tables["tx_backlog"].sort_values(["sku", "week"])
    for _, g in bl.groupby("sku"):     # week 1 opens with backlog carried over from the burn-in
        prev, cur = g.open_total.to_numpy()[:-1], g.iloc[1:]
        assert (prev + cur.demand - cur.shipped - cur.cancelled == cur.open_total).all()
    inv = seed_out.tables["tx_inventory"].merge(bl, on=["week", "sku"])
    assert (inv.backlog == inv.open_total).all()
    led = seed_out.tables["tx_ledger"].merge(bl, on=["week", "sku"])
    assert (led.shipped_x == led.shipped_y).all()


def test_ledger_receipts_match_goods_receipts(seed_out):
    t = seed_out.tables
    gr = t["tx_goods_receipts"].groupby(["week_received", "sku"]).qty_received.sum()
    led = t["tx_ledger"].set_index(["week", "sku"]).receipts
    bought = t["mdm_skus"].query("make_or_buy == 'buy'").sku
    led_buy = led[led.index.get_level_values("sku").isin(bought)]
    joined = pd.concat([led_buy, gr.rename_axis(["week", "sku"])], axis=1).fillna(0)
    assert (joined.iloc[:, 0] == joined.iloc[:, 1]).all()


def test_ledger_violation_raises():
    with pytest.raises(ConservationError):
        _ledger(5, {"A": 10}, {"A": 9}, {}, {}, {}, {})


# --------------------------------------------------------------------------- production

def test_capacity_respected_and_line2_logged(seed_out):
    cap = seed_out.tables["tx_capacity"]
    # available = installed after stoppages, plus any S&OP overtime
    assert (cap.available_capacity - cap.overtime_capacity <= cap.nominal_capacity).all()
    assert (cap.overtime_capacity >= 0).all()
    assert (cap.used <= cap.available_capacity).all()
    assert (cap[cap.line == "Line2"].used > 0).mean() > 0.9
    assert (cap.used / cap.nominal_capacity).max() > 0.90


# --------------------------------------------------------------------------- line stoppages

def test_festival_halves_both_lines(seed_out, gen_cfg):
    cap = seed_out.tables["tx_capacity"].set_index(["week", "line"])
    f = gen_cfg.line_outages.festival
    for week in f.weeks:
        for line in f.lines:
            row = cap.loc[(week, line)]
            assert row.available_capacity - row.overtime_capacity <= row.nominal_capacity * (1 - f.capacity_loss) + 1


def test_each_line_has_a_maintenance_shutdown_every_year(seed_out, gen_cfg):
    t = seed_out.tables
    cap = t["tx_capacity"].merge(t["calendar"][["week", "fiscal_year", "fiscal_quarter"]], on="week")
    down = cap[(cap.available_capacity - cap.overtime_capacity == 0) & (cap.fiscal_quarter == gen_cfg.line_outages.maintenance.quarter)]
    per_year = down.groupby(["fiscal_year", "line"]).size()
    assert len(per_year) == 5 * len(gen_cfg.line_outages.maintenance.lines)


def test_unplanned_stoppage_cuts_the_frozen_plan(seed0):
    al = seed0.tables["tx_allocation"]
    cut = al[al.limiting_material == "capacity"]
    assert len(cut) > 0
    assert (cut.allocated < cut.requested).all()


def test_planners_prebuild_before_planned_maintenance(seed0, seed1):
    gains = []
    for out in (seed0, seed1):
        inv = out.tables["tx_inventory"].pivot(index="week", columns="sku", values="on_hand")
        for e in out.events:
            if e.description.startswith("Planned maintenance") and "Line1" in e.targets and e.week_start > 8:
                fg = inv[["A", "B"]].sum(axis=1)
                gains.append(fg.loc[e.week_start - 1] - fg.loc[e.week_start - 7:e.week_start - 5].mean())
    assert np.mean(gains) > 0


def test_yield_logged_once_and_consistently(seed_out):
    t = seed_out.tables
    prod = t["tx_production"][t["tx_production"].week >= 1]
    merged = prod.merge(t["tx_yield"], on=["week", "sku"], suffixes=("_p", "_y"))
    assert len(merged) == len(t["tx_yield"])
    assert np.allclose(merged.yield_p, merged.yield_y)
    assert (t["tx_yield"]["yield"] <= 1).all()


def test_allocation_and_started_consistent(seed_out):
    t = seed_out.tables
    al = t["tx_allocation"]
    assert (al.started <= al.allocated).all() and (al.allocated <= al.requested).all()
    assert ((al.allocated < al.requested) == (al.limiting_material.fillna("") != "")).all()
    prod = t["tx_production"][t["tx_production"].week >= 1].merge(al, on=["week", "sku", "line"])
    assert (prod.plan == prod.requested).all()
    # good output = started x yield (yield is logged to 3 decimals, so allow 1 unit of rounding)
    assert ((prod.actual - prod.started * prod["yield"]).abs() <= 1).all()


def test_production_plans_are_whole_batches(seed_out, gen_cfg):
    prod = seed_out.tables["tx_production"].query("week >= 1")
    batch = prod.sku.map(gen_cfg.operations.batches)
    assert (prod.plan % batch == 0).all()


def test_make_lead_time_stretches_when_overloaded(seed_out):
    po = seed_out.tables["tx_production_orders"]
    assert (po.actual_completion_week >= po.planned_completion_week).all()
    assert (po.actual_completion_week > po.planned_completion_week).sum() > 0


# --------------------------------------------------------------------------- customers

def test_service_is_realistic(seed_out):
    bl = seed_out.tables["tx_backlog"]
    fill = 1 - bl.new_backlog.sum() / bl.demand.sum()
    assert 0.88 <= fill <= 0.995
    assert bl.cancelled.sum() / bl.demand.sum() < 0.05


def test_all_backlog_fates_occur_and_follow_the_season(seed0, seed1):
    bl = pd.concat([s.tables["tx_backlog"].merge(s.tables["calendar"][["week", "fiscal_quarter"]], on="week")
                    for s in (seed0, seed1)])
    fates = set(bl.loc[bl.new_backlog > 0, "new_disposition"])
    assert fates == {"on_time", "lump", "cancel"}
    # Pump A customers walk away at once (patience 0), so the share of each quarter's
    # shortfall that is cancelled follows the seasonal mix: peak seasons Q1/Q3 highest.
    a = bl[bl.sku == "A"].groupby("fiscal_quarter")[["cancelled", "new_backlog"]].sum()
    rate = (a.cancelled / a.new_backlog.where(a.new_backlog > 0)).dropna()
    peak = [rate[q] for q in ("Q1", "Q3") if q in rate]
    off = [rate[q] for q in ("Q2", "Q4") if q in rate]
    assert peak and off and min(peak) > max(off)


def test_lumps_ship_at_quarter_ends(seed_out):
    t = seed_out.tables
    cal = t["calendar"]
    quarter_end = set(cal.groupby(["fiscal_year", "fiscal_quarter"]).week.max())
    released = t["tx_backlog"].query("released_lump > 0").week
    assert set(released) <= quarter_end


# --------------------------------------------------------------------------- inventory

def test_excess_inventory_exists(seed_out):
    t = seed_out.tables
    nw = t["gnn_node_week_features"].assign(sku=lambda d: d.node_id.str[3:])
    d = t["tx_demand"].pivot(index="week", columns="sku", values="forecast")
    per_pump = {"A": (1, 0), "B": (0, 1), "C": (1, 1), "D": (1, 1), "E": (1, 1), "F": (1, 1), "G": (3, 3)}
    nw["req"] = [per_pump[s][0] * d.loc[w, "A"] + per_pump[s][1] * d.loc[w, "B"]
                 for s, w in zip(nw.sku, nw.week)]
    excess = nw.on_hand > 1.5 * (nw.safety_stock + nw.req)
    assert 0.05 <= excess.mean() <= 0.40


# --------------------------------------------------------------------------- suppliers

def _orders(t):
    po, gr = t["tx_purchase_orders"], t["tx_goods_receipts"]
    m = po.merge(gr[["po_id", "actual_week", "qty_received", "otif_flag"]], on="po_id")
    return m[m.week_placed >= 1]


def test_orders_respect_moq_and_lot_multiple(seed_out, gen_cfg):
    po = seed_out.tables["tx_purchase_orders"].query("week_placed >= 1")
    for sku, g in po.groupby("sku"):
        lot = gen_cfg.operations.lots[sku]
        assert (g.qty_ordered >= lot.moq).all() and (g.qty_ordered % lot.multiple == 0).all()


def test_promise_follows_current_quote(seed_out):
    t = seed_out.tables
    po = t["tx_purchase_orders"].query("week_placed >= 1")
    q = t["tx_supplier_quotes"].rename(columns={"week": "week_placed"})
    m = po.merge(q, on=["week_placed", "supplier"])
    assert (m.promised_week - m.week_placed == m.quoted_lt_wk).all()
    master = t["mdm_suppliers"].set_index("supplier").nominal_lt_wk
    assert (m.quoted_lt_wk != m.supplier.map(master)).any()       # quotes do move


def test_actual_vs_agreed_lead_time_varies(seed_out):
    m = _orders(seed_out.tables)
    dev = m.actual_week - m.promised_week
    assert (dev < 0).any() and (dev == 0).mean() > 0.5 and (dev > 0).any()


def test_drift_makes_supplier_later(seed_out):
    m = _orders(seed_out.tables)
    checked = 0
    for e in seed_out.events:
        if e.type != "lead_time_drift":
            continue
        mine = m[m.supplier == e.targets[0]]
        late_half = mine[mine.week_placed.between((e.week_start + e.week_end) // 2, e.week_end)]
        far = mine[(mine.week_placed < e.week_start - 15) | (mine.week_placed > e.week_end + 15)]
        if len(late_half) >= 2 and len(far) >= 10:
            assert (late_half.actual_week - late_half.promised_week).mean() > \
                   (far.actual_week - far.promised_week).mean()
            checked += 1
    assert checked >= 1


def test_availability_hits_configured_level(seed_out):
    perf = seed_out.tables["tx_supplier_performance"].set_index(["week", "supplier"])
    for e in seed_out.events:
        if e.type == "supply_short" and e.shape == "flat":
            for s in e.targets:
                window = perf.loc[(slice(e.week_start, e.week_end), s), "availability"]
                assert window.min() == pytest.approx(e.magnitude, abs=0.01)


def test_steel_step_visible(seed0):
    prices = seed0.tables["tx_prices"].query("commodity == 'steel'").set_index("week").price
    step = next(e for e in seed0.events if e.type == "commodity" and e.shape == "step")
    after = prices.loc[step.week_start:step.week_start + 10].mean()
    before = prices.loc[step.week_start - 10:step.week_start - 1].mean()
    assert after / before > 1 + step.magnitude * 0.6


def test_expedites_move_arrival_earlier(seed_out):
    ex = seed_out.tables["tx_expedites"]
    assert len(ex) > 0
    assert (ex.new_arrival_week == ex.old_arrival_week - 1).all()
    assert (ex.new_arrival_week > ex.week).all()
