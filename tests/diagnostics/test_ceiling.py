"""Phase 6E tests B and D: the generator trace, the best possible predictions, the shuffled graph."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import load_generator_config
from hgwm.datagen.generate import generate_seed
from hgwm.diagnostics.ceiling import (
    allocation_ceiling,
    delay_distribution,
    fill_median,
    lead_time_ceiling,
    production_ceiling,
    trace_seed,
)
from hgwm.diagnostics.shuffle import reverse_pairs, shuffle_edges
from hgwm.operators.heads import DELAY_CLASSES

ROOT = Path(__file__).resolve().parents[2]
WEEKS = 80


@pytest.fixture(scope="module")
def gen():
    cfg = load_generator_config(ROOT / "config" / "data_gen.yaml", weeks=WEEKS)
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    return cfg, calib


@pytest.fixture(scope="module")
def traced(gen):
    cfg, calib = gen
    return trace_seed(cfg, calib, 3)


def test_trace_does_not_change_the_data(gen):
    cfg, calib = gen
    plain = generate_seed(cfg, calib, 3)
    seen = []
    traced = generate_seed(cfg, calib, 3, trace=lambda kind, rec: seen.append(kind))
    assert {"po", "line"} <= set(seen)
    for name, df in plain.tables.items():
        pd.testing.assert_frame_equal(df, traced.tables[name], obj=name)


def test_true_rule_reproduces_every_allocation(gen, traced):
    cfg, _ = gen
    a = allocation_ceiling(traced[1], cfg, seed=0, draws=20)
    assert len(a) > 100 and (a["alloc_true_rule"] == a["alloc_recorded"]).all()
    assert (a["alloc_known_median"] >= 0).all()


def test_actual_delays_are_possible_and_rates_match(gen, traced):
    cfg, calib = gen
    ceil = lead_time_ceiling(traced[0], cfg.operations.supplier)
    probs = ceil[[f"p_class_{d}" for d in DELAY_CLASSES]].to_numpy()
    np.testing.assert_allclose(probs.sum(1), 1.0)
    out = generate_seed(cfg, calib, 3)
    po = out.tables["tx_purchase_orders"].merge(out.tables["tx_goods_receipts"][["po_id", "week_received"]], on="po_id")
    ex = set(out.tables["tx_expedites"]["po_id"])
    po = po[~po["po_id"].isin(ex)].merge(ceil, on="po_id")
    delay = np.clip(po["week_received"] - po["promised_week"], DELAY_CLASSES[0], DELAY_CLASSES[-1]).astype(int)
    p_actual = po[[f"p_class_{d}" for d in DELAY_CLASSES]].to_numpy()[np.arange(len(po)), delay - DELAY_CLASSES[0]]
    assert len(po) > 30 and (p_actual > 0).all()


def test_delay_distribution_cases(gen):
    beh = gen[0].operations.supplier
    calm = delay_distribution(0.0, 0, False, quote=4, beh=beh)
    assert calm[DELAY_CLASSES.index(-1)] == pytest.approx(beh.early_prob)
    assert calm[DELAY_CLASSES.index(0)] == pytest.approx(1 - beh.early_prob)
    assert delay_distribution(0.0, 0, False, quote=1, beh=beh)[DELAY_CLASSES.index(0)] == 1.0   # no early at 1 wk
    drift = delay_distribution(0.0, 5, False, quote=4, beh=beh)
    assert drift[-1] == pytest.approx(1.0)                                                      # open top class
    surge = delay_distribution(0.3, 0, True, quote=4, beh=beh)
    assert surge.sum() == pytest.approx(1.0) and surge[DELAY_CLASSES.index(1):].sum() > 0.5
    assert fill_median(100, 0.2, 1.0, beh) == 1.0
    assert fill_median(100, 0.2, 0.55, beh) == 0.55
    assert fill_median(100, 1.0, 1.0, beh) < 1.0                                                # short is likely


def test_production_and_yield_ceilings(gen, traced):
    prod, yld = production_ceiling(traced[1], gen[0])
    assert len(prod) == len(yld) > 100
    alloc = pd.DataFrame([{"week": r["week"], "sku": p, "alloc": q} for r in traced[1] for p, q in r["alloc"].items()])
    m = prod.merge(alloc, on=["week", "sku"])
    assert (m["started_best"] <= m["alloc"]).all() and (m["started_best"] >= 0).all()


# --------------------------------------------------------------------------- test D: shuffled graph

def _edges():
    return {("a", "to", "b"): torch.tensor([[0, 1, 2, 2], [0, 1, 1, 0]]),
            ("b", "from", "a"): torch.tensor([[0, 1, 1, 0], [0, 1, 2, 2]]),
            ("a", "self", "a"): torch.tensor([[0, 1], [1, 2]])}


def test_shuffle_keeps_link_counts_and_reverse_links():
    e = _edges()
    pairs = reverse_pairs(e)
    assert pairs[("a", "to", "b")] == ("b", "from", "a") and pairs[("a", "self", "a")] is None
    s = shuffle_edges(e, seed=1)
    for k, v in e.items():
        assert v.shape == s[k].shape
        for row in (0, 1):
            assert sorted(v[row].tolist()) == sorted(s[k][row].tolist())          # same links per node
    assert torch.equal(s[("b", "from", "a")], s[("a", "to", "b")].flip(0))
    assert {tuple(x) for x in s[("a", "to", "b")].T.tolist()} != {tuple(x) for x in e[("a", "to", "b")].T.tolist()}
    assert torch.equal(shuffle_edges(e, seed=1)[("a", "to", "b")], s[("a", "to", "b")])   # reproducible
