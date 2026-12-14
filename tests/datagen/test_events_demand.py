"""Event calendars and demand / forecast generation."""
from __future__ import annotations

import numpy as np
import pytest

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.demand import base_profiles, realise
from hgwm.datagen.events import Event, _clashes, calendar_for_seed, shape_profile
from hgwm.datagen.forecast import _adjustment_matrix, _snapshots
from hgwm.datagen.generate import rng_streams


def _tl(cfg):
    return Timeline(cfg.run.weeks, cfg.run.burn_in_weeks, cfg.run.start_date)


def test_reference_calendar_is_config_plus_capacity_and_planned_outages(gen_cfg):
    events = calendar_for_seed(gen_cfg, 0, rng_streams(0)["events"], _tl(gen_cfg))
    outages = gen_cfg.line_outages
    n_years = 5
    expected = (len(gen_cfg.events.reference) + len(gen_cfg.capacity_expansion.new_capacity)
                + len(outages.festival.weeks) + n_years * len(outages.maintenance.lines))
    assert len(events) == expected
    cap = [e for e in events if e.type == "capacity_expansion"]
    assert {e.week_start for e in cap} == {gen_cfg.capacity_expansion.reference_week}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planned_outages_every_seed(gen_cfg, seed):
    tl = _tl(gen_cfg)
    events = calendar_for_seed(gen_cfg, seed, rng_streams(seed)["events"], tl)
    festival = [e for e in events if e.type == "line_outage" and e.week_start in gen_cfg.line_outages.festival.weeks
                and e.announced_weeks == gen_cfg.line_outages.festival.announced_weeks]
    assert len(festival) == len(gen_cfg.line_outages.festival.weeks)
    pos = tl.fiscal_positions()
    quarter = {int(t): int(q) for t, q in zip(tl.ts, pos.quarter)}
    maint = [e for e in events if e.description.startswith("Planned maintenance")]
    assert len(maint) == 5 * len(gen_cfg.line_outages.maintenance.lines)
    assert all(quarter[e.week_start] == 2 and e.announced_weeks > 0 for e in maint)


def test_power_cuts_only_in_allowed_quarter(gen_cfg):
    tl = _tl(gen_cfg)
    quarter = {int(t): int(q) for t, q in zip(tl.ts, tl.fiscal_positions().quarter)}
    for seed in (1, 2, 3, 4):
        events = calendar_for_seed(gen_cfg, seed, rng_streams(seed)["events"], tl)
        cuts = [e for e in events if e.description.startswith("Power cuts")]
        assert all(quarter[e.week_start] == 1 for e in cuts)


def test_random_calendars_differ_by_seed_and_repeat_per_seed(gen_cfg):
    a1 = calendar_for_seed(gen_cfg, 1, rng_streams(1)["events"], _tl(gen_cfg))
    a1_again = calendar_for_seed(gen_cfg, 1, rng_streams(1)["events"], _tl(gen_cfg))
    a2 = calendar_for_seed(gen_cfg, 2, rng_streams(2)["events"], _tl(gen_cfg))
    assert a1 == a1_again
    assert a1 != a2


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_random_events_in_bounds_without_clashes(gen_cfg, seed):
    events = calendar_for_seed(gen_cfg, seed, rng_streams(seed)["events"], _tl(gen_cfg))
    assert all(1 <= e.week_start <= e.week_end <= gen_cfg.run.weeks for e in events)
    for i, a in enumerate(events):
        for b in events[i + 1:]:
            if a.type != "capacity_expansion":
                assert not _clashes(a, b)


def test_shape_profiles():
    ts = np.arange(1, 21)
    tri = shape_profile(Event("commodity", 5, 15, ("steel",), 0.3, "triangle", ""), ts)
    assert tri[ts == 10][0] == pytest.approx(1.0)
    assert tri[ts < 5].sum() == 0 and tri[ts > 15].sum() == 0
    step = shape_profile(Event("commodity", 8, 8, ("steel",), 0.1, "step", ""), ts)
    assert step[ts >= 8].min() == 1 and step[ts < 8].max() == 0


def test_base_demand_growth_and_b_q4_peak(gen_cfg, calib):
    tl = Timeline(gen_cfg.run.weeks, 0, gen_cfg.run.start_date)
    base = base_profiles(gen_cfg, calib, tl)
    lo, hi = gen_cfg.demand.growth_bounds
    for sku, series in base.items():
        growth = series[-52:].mean() / series[:52].mean()
        assert (1 + lo) ** 3.5 < growth < (1 + hi) ** 4.5, sku
    q = tl.fiscal_positions().quarter
    detrended = base["B"] / np.convolve(base["B"], np.ones(52) / 52, mode="same")
    middle = slice(52, len(q) - 52)
    by_q = [detrended[middle][q[middle] == k].mean() for k in (1, 2, 3, 4)]
    assert np.argmax(by_q) == 3


def test_calibration_must_cover_every_finished_sku(gen_cfg, calib):
    from dataclasses import replace

    from hgwm.datagen.calibration import CalibrationError

    partial = replace(calib, levels={"A": calib.levels["A"]})
    with pytest.raises(CalibrationError, match="B"):
        base_profiles(gen_cfg, partial, Timeline(gen_cfg.run.weeks, 0, gen_cfg.run.start_date))


def test_realise_non_negative_integers():
    rng = np.random.default_rng(0)
    d = realise(np.full(500, 10.0), np.ones(500), 0.5, rng)
    assert d.dtype == np.int64 and d.min() >= 0
    assert d.mean() == pytest.approx(10, rel=0.1)


def _quiet_cfg(gen_cfg):
    """Config with judgement and lag noise switched off (to test the mechanics)."""
    fc = gen_cfg.demand.forecast.model_copy(update={"judgement_sd": 0.0, "lag_sd": 0.0,
                                                   "bias": {"A": 1.0, "B": 1.0}})
    return gen_cfg.model_copy(update={"demand": gen_cfg.demand.model_copy(update={"forecast": fc})})


def test_forecast_learns_from_history_and_misses_unannounced_spike(gen_cfg):
    cfg = _quiet_cfg(gen_cfg)
    n = 60
    base, season = np.full(n, 100.0), np.ones(n)
    actual = base.copy()
    actual[30:35] = 160
    snaps = _snapshots("A", base, season, actual, 0.0, np.ones((n, 13)), cfg, np.random.default_rng(0))
    assert snaps[29, 0] == pytest.approx(100, abs=1)     # made before the spike: unaware
    assert snaps[30, 0] > snaps[29, 0]                    # learns once the spike is observed
    assert snaps[35, 0] > 100                             # and lags back down afterwards


def test_announced_event_enters_forecast_before_it_starts():
    ts = np.arange(1, 61)
    ev = Event("demand_spike", 30, 34, ("A",), 0.4, "flat", "", announced_weeks=5)
    adj = _adjustment_matrix((ev,), "A", ts, 13, optimism=0.8, share=0.5, alpha=0.15)
    assert adj[24, 4] == pytest.approx(1.2)               # made week 25, target week 30
    assert adj[22, 6] == pytest.approx(1.0)               # made before the announcement


def test_forecast_accuracy_near_target(seed_out, gen_cfg):
    d = seed_out.tables["tx_demand"]
    target = gen_cfg.demand.forecast.target_accuracy
    for sku, g in d.groupby("sku"):
        accuracy = 1 - (g.forecast - g.actual).abs().sum() / g.actual.sum()
        assert abs(accuracy - target) < 0.06, (sku, accuracy)


def test_snapshots_consistent_and_worse_further_ahead(seed_out):
    t = seed_out.tables
    snaps, d = t["tx_forecast_snapshots"], t["tx_demand"]
    lag1 = snaps[snaps.lag == 1].rename(columns={"target_week": "week"})
    merged = d.merge(lag1, on=["week", "sku"], suffixes=("", "_snap"))
    assert (merged.forecast == merged.forecast_snap).all()
    errs = []
    for lag in (1, 8):
        m = snaps[snaps.lag == lag].rename(columns={"target_week": "week"}).merge(d, on=["week", "sku"])
        errs.append((m.forecast_x - m.actual).abs().sum() / m.actual.sum())
    assert errs[1] > errs[0] - 0.02
