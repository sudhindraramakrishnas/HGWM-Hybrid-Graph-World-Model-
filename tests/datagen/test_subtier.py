"""Phase 6E test C: the hidden sub-supplier option of the generator."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import GeneratorConfig, SubtierSpec, load_generator_config
from hgwm.datagen.generate import generate_seed
from hgwm.diagnostics.ceiling import trace_seed

ROOT = Path(__file__).resolve().parents[2]
WEEKS = 120


@pytest.fixture(scope="module")
def cfgs():
    off = load_generator_config(ROOT / "config" / "data_gen.yaml", weeks=WEEKS)
    on = off.model_copy(update={"subtier": SubtierSpec(enabled=True)})
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", off.demand.growth_bounds,
                             off.demand.residual_damping)
    return off, on, calib


def test_episodes_hit_real_deliveries_but_not_the_published_otif(cfgs):
    off, on, calib = cfgs
    a, b = generate_seed(off, calib, 4), generate_seed(on, calib, 4)
    assert "diagnostics_subtier" not in a.tables
    ep = b.tables["diagnostics_subtier"]
    assert set(ep["supplier"]) == {"S4", "S5"} and 4 <= len(ep) <= 6
    first, then = ep[ep["supplier"] == "S5"].reset_index(drop=True), ep[ep["supplier"] == "S4"].reset_index(drop=True)
    lag = then["week_start"] - first["week_start"]
    assert lag.between(2, 3).all() and (then["week_end"] - then["week_start"] + 1).between(4, 10).all()
    for name in ("tx_supplier_performance", "events_ground_truth", "tx_demand"):
        pd.testing.assert_frame_equal(a.tables[name], b.tables[name], obj=name)       # nothing published changes

    pos, _ = trace_seed(on, calib, 4)
    pos_off, _ = trace_seed(off, calib, 4)
    p_on = {r["po_id"]: r["p_miss"] for r in pos}
    hit = [r for r in pos_off if r["supplier"] in ("S4", "S5") and r["po_id"] in p_on
           and any(e.week_start <= r["week"] <= e.week_end and e.supplier == r["supplier"] for e in ep.itertuples())]
    assert hit and all(p_on[r["po_id"]] >= r["p_miss"] for r in hit)
    assert any(p_on[r["po_id"]] > r["p_miss"] + 0.1 for r in hit)


def test_subtier_needs_known_suppliers(cfgs):
    off, _, _ = cfgs
    data = off.model_dump(by_alias=True)
    data["subtier"] = {"enabled": True, "first": "S99"}
    with pytest.raises(ValueError, match="subtier"):
        GeneratorConfig.model_validate(data)
