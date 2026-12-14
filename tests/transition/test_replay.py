"""The bookkeeping replays every seed's history exactly (ledger, consumption, backlog)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from hgwm.data.loader import load_dataset
from hgwm.datagen.config import load_generator_config
from hgwm.graph.build_graph import build_static_graph
from hgwm.transition.network import build_wm_network
from hgwm.transition.replay import HistoryReplay, compare_with_history, lump_release_weeks, run_replay
from hgwm.transition.state import BookkeepingError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def patience():
    cfg = load_generator_config(ROOT / "config" / "data_gen.yaml")
    return {sku: spec.patience_weeks for sku, spec in cfg.demand.backlog.items()}


def _replay(k, schema, patience):
    path = ROOT / "data" / f"seed_{k}"
    if not (path / "tx_backlog_opening.csv").exists():
        pytest.skip(f"{path} missing or generated before tx_backlog_opening existed")
    ds = load_dataset(path)
    return HistoryReplay(ds, build_wm_network(build_static_graph(ds, schema)), patience)


@pytest.mark.parametrize("k", range(5))
def test_replay_is_exact(k, schema, patience):
    replay = _replay(k, schema, patience)
    results = run_replay(replay)
    assert len(results) == 260
    diffs = compare_with_history(replay, results)
    assert diffs.empty, diffs.head(10).to_string()


def test_replay_detects_a_wrong_customer_rule(schema, patience):
    """Negative control: a wrong patience must show up as mismatches."""
    replay = _replay(0, schema, patience)
    wrong = HistoryReplay(replay.ds, replay.net, {**patience, "A": patience["A"] + 1})
    diffs = compare_with_history(wrong, run_replay(wrong))
    assert not diffs.empty and "cancelled" in set(diffs["field"])


def _with_week1_arrival_change(replay, delta):
    state = replay.opening_state()
    sku = int(state.pipeline[:, 0].argmax())                      # something arrives in week 1
    pipeline = state.pipeline.clone()
    pipeline[sku, 0] += delta
    replay.opening_state = lambda: replace(state, pipeline=pipeline)
    return replay


def test_replay_detects_a_phantom_arrival(schema, patience):
    replay = _with_week1_arrival_change(_replay(0, schema, patience), +1)
    diffs = compare_with_history(replay, run_replay(replay))
    assert {"receipts", "closing"} <= set(diffs["field"])


def test_replay_refuses_a_lost_arrival(schema, patience):
    """Losing a unit drives a fully used part negative: the bookkeeping raises, never clamps."""
    replay = _with_week1_arrival_change(_replay(0, schema, patience), -1)
    with pytest.raises(BookkeepingError, match="exceeds stock"):
        run_replay(replay)


def test_lump_release_weeks_are_quarter_ends(schema, patience):
    replay = _replay(0, schema, patience)
    cal = replay.ds.table("calendar")
    rel = lump_release_weeks(cal)
    ends = set(cal.groupby(["fiscal_year", "fiscal_quarter"])["week"].max())
    assert all(r in ends or r > cal["week"].max() for r in rel.values())
    assert all(rel[t] >= t + 2 for t in rel)
