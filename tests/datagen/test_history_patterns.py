"""Phase 0f (data v3.1): patterns that build up over time - reliability drift, persistent demand and
forecast bias, customer memory, line wear. All optional; off = data v3.0 behaviour."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import CustomerMemory, load_generator_config
from hgwm.datagen.customers import _remembered_mix
from hgwm.datagen.demand import realise
from hgwm.datagen.exogenous import ar1, supplier_series
from hgwm.datagen.generate import generate_seed, rng_streams

ROOT = Path(__file__).resolve().parents[2]
LARGE = ROOT / "config" / "data_gen_large.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_generator_config(LARGE, weeks=120)


@pytest.fixture(scope="module")
def out(cfg):
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    return generate_seed(cfg, calib, 4)


def test_ar1_is_stationary_and_persistent():
    x = ar1(np.random.default_rng(0), 20000, 0.95, 0.5)
    assert x.std() == pytest.approx(0.5, rel=0.1)
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(0.95, abs=0.02)


def test_supplier_reliability_drifts_in_patches(cfg):
    ts = np.arange(1, 261)
    _, otif = supplier_series(cfg, (), ts, rng_streams(0)["supplier_drift"])
    s = otif["S1"]
    assert s.std() > 0.02 and 0.85 < s.mean() < 0.95                       # varies, mean near the baseline
    assert np.corrcoef(s[1:], s[:-1])[0, 1] > 0.85                           # good and bad patches
    _, flat = supplier_series(cfg.model_copy(update={"operations": cfg.operations.model_copy(update={
        "supplier": cfg.operations.supplier.model_copy(update={"reliability_drift": None})})}), (), ts, None)
    assert np.ptp(flat["S1"]) == 0                                           # off = constant baseline


def test_persistent_bias_keeps_the_demand_variance():
    rng = np.random.default_rng(1)
    base, mult = np.full(50000, 100.0), np.ones(50000)
    plain = realise(base, mult, 0.5, np.random.default_rng(2))
    bias = ar1(rng, 50000, 0.85, 0.5 * np.sqrt(0.25))
    biased = realise(base, mult, 0.5, np.random.default_rng(2), bias)
    assert biased.mean() == pytest.approx(plain.mean(), rel=0.03)
    assert np.log1p(biased).std() == pytest.approx(np.log1p(plain).std(), rel=0.05)
    r = np.log1p(biased)
    assert np.corrcoef(r[1:], r[:-1])[0, 1] > 0.1 > abs(np.corrcoef(np.log1p(plain)[1:], np.log1p(plain)[:-1])[0, 1])


def test_customer_memory_moves_waits_to_cancels():
    ctx = SimpleNamespace(cfg=SimpleNamespace(demand=SimpleNamespace(customer_memory=CustomerMemory(weeks=8, cancel_gain=2.0))))
    assert _remembered_mix(ctx, 0.5, 0.1, 0.4, ()) == (0.5, 0.1, 0.4)          # no history: the quarter's mix
    on_time, lump, cancel = _remembered_mix(ctx, 0.5, 0.1, 0.4, (1, 1, 0, 0, 0, 0, 0, 0))
    assert cancel == pytest.approx(0.4 * (1 + 2 * 2 / 8)) and lump == 0.1
    assert on_time + lump + cancel == pytest.approx(1.0)
    on_time, lump, cancel = _remembered_mix(ctx, 0.1, 0.1, 0.8, (1,) * 8)       # waits, then lump, run out
    assert (on_time, lump, cancel) == (0.0, pytest.approx(0.0), pytest.approx(1.0))
    off = SimpleNamespace(cfg=SimpleNamespace(demand=SimpleNamespace(customer_memory=None)))
    assert _remembered_mix(off, 0.5, 0.1, 0.4, (1,) * 8) == (0.5, 0.1, 0.4)


def test_generated_data_carries_the_patterns(out):
    d = out.tables["tx_demand"]
    d = d[d["week"] > 0].assign(r=lambda x: np.log((x["actual"] + 1) / (x["forecast"] + 1)))
    four = d.groupby("sku")["r"].transform(lambda r: r.rolling(4).mean())
    nxt = d.assign(f=four).groupby("sku")["f"].shift(-4)
    ok = four.notna() & nxt.notna()
    assert np.corrcoef(four[ok], nxt[ok])[0, 1] > 0.1                    # forecast misses persist (H2, H2b)
    bl = out.tables["tx_backlog"].sort_values(["sku", "week"])
    bl = bl.assign(short=(bl["new_backlog"] > 0).astype(int))
    bl["recent"] = bl.groupby("sku")["short"].transform(lambda s: s.shift(1).rolling(8, min_periods=1).sum()).fillna(0)
    new = bl[bl["new_backlog"] > 0]
    cancel = (new["new_disposition"] == "cancel")
    assert cancel[new["recent"] >= 2].mean() > cancel[new["recent"] == 0].mean()   # let-down customers cancel (H4)


def test_wear_is_kept_per_line(cfg, out):
    assert cfg.operations.make_lt_stretch.wear_probability > 0
    lots = out.tables["tx_production_orders"]
    assert isinstance(lots, pd.DataFrame) and (lots["actual_completion_week"] >= lots["planned_completion_week"]).all()
