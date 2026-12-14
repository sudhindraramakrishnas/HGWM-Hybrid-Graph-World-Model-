"""Decision examples (behavior prior) and temporal splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hgwm.data.decisions import build_decisions
from hgwm.data.periods import week_periods
from hgwm.data.splits import (SplitConfig, assign_splits, censor_after, event_windows,
                              rolling_origin_folds)


@pytest.fixture(scope="module")
def decisions(seed_ds, seed_graph, seed_tensors, seed_triples):
    return build_decisions(seed_ds, seed_graph, seed_tensors, seed_triples, "seed_0")


def test_one_complete_row_per_example_week(decisions, seed_triples):
    assert decisions["week"].tolist() == list(seed_triples.example_weeks)
    numeric = decisions.select_dtypes("number")
    assert np.isfinite(numeric.to_numpy()).all()
    assert (decisions["dataset"] == "seed_0").all()
    assert decisions["fiscal_year"].iloc[0] == "FY22"


def test_state_is_close_of_previous_week(decisions, seed_ds):
    inv = seed_ds.table("tx_inventory").set_index(["week", "sku"])
    row = decisions.set_index("week").loc[120]
    assert row["state__A__on_hand"] == inv.loc[(119, "A"), "on_hand"]
    assert row["state__B__backlog"] == inv.loc[(119, "B"), "backlog"]


def test_context_forecast_is_what_was_known_before_the_week(decisions, seed_ds):
    d = seed_ds.table("tx_demand").set_index(["week", "sku"])
    row = decisions.set_index("week").loc[120]
    assert row["ctx__A__forecast_next1"] == d.loc[(120, "A"), "forecast"]      # lag-1, made week 119
    assert row["ctx__A__forecast_next13"] > row["ctx__A__forecast_next4"] > row["ctx__A__forecast_next1"]
    assert not any(c.startswith(("ctx__A__demand", "state__A__demand")) for c in decisions.columns)


def test_actions_and_scale(decisions, seed_triples):
    a = seed_triples.actions
    expected = a[(a["week"] == 120) & (a["sku"] == "D") & (a["action"] == "order_qty")]["value"].item()
    assert decisions.set_index("week").loc[120, "action__D__order_qty"] == expected
    assert (decisions["scale__total"] > 0).all()
    np.testing.assert_allclose(decisions["scale__total"], decisions["scale__A"] + decisions["scale__B"])


def test_periods_fallback_without_calendar(dataset):
    p = week_periods(dataset, [1, 13, 14, 53])
    assert p["fiscal_year"].tolist() == ["Y1", "Y1", "Y1", "Y2"]
    assert p["fiscal_quarter"].tolist() == ["Q1", "Q1", "Q2", "Q1"]


# --------------------------------------------------------------------------- splits

def test_approved_split(split_cfg, seed_triples):
    weeks = assign_splits(seed_triples.example_weeks, split_cfg)
    assert weeks["split"].value_counts().to_dict() == {"train": 181, "validation": 39, "test": 39}
    assert weeks["split"].notna().all()
    order = weeks["split"].map({"train": 0, "validation": 1, "test": 2})
    assert order.is_monotonic_increasing                   # temporal, never shuffled
    assert split_cfg.weeks("validation")[0] == 183 and split_cfg.holdout_seeds == ()


@pytest.mark.parametrize("splits,msg", [
    ({"train": [2, 100], "validation": [90, 120], "test": [121, 130]}, "start the week after"),
    ({"train": [2, 100], "validation": [105, 120], "test": [121, 130]}, "start the week after"),
    ({"validation": [2, 100], "train": [101, 120], "test": [121, 130]}, "exactly"),
    ({"train": [50, 10], "validation": [11, 20], "test": [21, 30]}, "start 50 > end 10"),
])
def test_invalid_splits_rejected(splits, msg):
    with pytest.raises(ValueError, match=msg):
        SplitConfig.model_validate({"splits": splits, "rolling_origin":
                                    {"min_train_weeks": 10, "horizon_weeks": 4, "step_weeks": 13}})


def test_rolling_origin_folds_stay_inside_train(split_cfg):
    folds = rolling_origin_folds(split_cfg)
    start, end = split_cfg.splits["train"]
    assert len(folds) >= 8
    for f in folds:
        assert f["fit"][0] == start and f["fit"][1] + 1 == f["evaluate"][0]
        assert f["evaluate"][1] <= end
        assert f["evaluate"][1] - f["evaluate"][0] + 1 == split_cfg.rolling_origin.horizon_weeks
    assert [f["fit"][1] for f in folds] == sorted(f["fit"][1] for f in folds)


def test_censor_after_hides_receipts_beyond_split_end():
    lt = pd.DataFrame({"week_placed": [100, 178, 180, 190], "week_received": [104, 181, 186, 195],
                       "qty_received": [10.0] * 4, "lead_time_wk": [4.0, 3.0, 6.0, 5.0],
                       "delay_vs_quote_wk": [0.0] * 4, "fill_ratio": [1.0] * 4, "censored": [False] * 4})
    out = censor_after(lt, 182)
    assert out["week_placed"].tolist() == [100, 178, 180]           # placed after the end: dropped
    assert out["censored"].tolist() == [False, False, True]
    assert np.isnan(out.loc[2, "lead_time_wk"]) and out.loc[2, "min_lead_time_wk"] == 3
    assert out.loc[1, "lead_time_wk"] == 3


def test_event_windows_tag_every_overlapping_split(split_cfg):
    events = pd.DataFrame({"week_start": [10, 180, 230], "week_end": [20, 190, 235],
                           "type": ["a", "b", "c"], "description": ["x", "y", "z"]})
    tagged = event_windows(events, split_cfg)
    assert tagged.groupby("type")["split"].apply(list).to_dict() == {
        "a": ["train"], "b": ["train", "validation"], "c": ["test"]}
