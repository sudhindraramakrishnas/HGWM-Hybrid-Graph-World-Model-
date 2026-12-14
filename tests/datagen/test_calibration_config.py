"""Calibration (Shakti shapes) and generator config validation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from hgwm.datagen.calibration import (
    CalibrationError, damped_levels, fiscal_year_end, load_calibration, quarterly_factors,
)
from hgwm.datagen.config import ConfigError, load_generator_config

ROOT = Path(__file__).resolve().parents[2]
GEN_CONFIG = ROOT / "config" / "data_gen.yaml"
CALIBRATION = ROOT / "config" / "shakti_calibration.yaml"


def test_growth_clamped_into_band(calib, gen_cfg):
    lo, hi = gen_cfg.demand.growth_bounds
    for lv in calib.levels.values():
        assert lo <= lv.used_growth <= hi
        assert lv.log_levels[0] == 0.0
    assert calib.levels["B"].raw_growth > hi            # solar segment grew faster: capped
    assert calib.levels["B"].used_growth == pytest.approx(hi)
    assert calib.levels["A"].used_growth == pytest.approx(calib.levels["A"].raw_growth)


def test_damping_keeps_part_of_the_swing():
    values = np.array([100, 80, 120, 150, 160.0])
    full = damped_levels(values, tuple("abcde"), (0.0, 1.0), damping=1.0)
    half = damped_levels(values, tuple("abcde"), (0.0, 1.0), damping=0.5)
    none = damped_levels(values, tuple("abcde"), (0.0, 1.0), damping=0.0)
    dip = lambda lv: lv.log_levels[1] - math.log1p(lv.used_growth)   # noqa: E731
    assert dip(full) < dip(half) < dip(none)


def test_quarterly_factors_mean_one_and_q4_peak(calib):
    f = calib.quarterly_factors
    assert np.mean(f) == pytest.approx(1.0)
    assert max(f) == f[3]


def test_excluded_year_changes_factors():
    raw = yaml.safe_load(CALIBRATION.read_text(encoding="utf-8"))
    with_fy23 = quarterly_factors(raw["quarterly_total"], exclude=set())
    without = quarterly_factors(raw["quarterly_total"], exclude={"FY23"})
    assert with_fy23 != without


def test_fiscal_year_labels():
    assert fiscal_year_end("FY22") == 2022
    with pytest.raises(CalibrationError):
        fiscal_year_end("2022")


def test_missing_calibration_file(tmp_path):
    with pytest.raises(CalibrationError):
        load_calibration(tmp_path / "nope.yaml", (0.1, 0.2), 0.5)


def _write_cfg(tmp_path, mutate):
    raw = yaml.safe_load(GEN_CONFIG.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_config_rejects_unknown_bom_sku(tmp_path):
    path = _write_cfg(tmp_path, lambda r: r["network"]["bom"].append(["A", "ZZ", 1]))
    with pytest.raises(ConfigError, match="unknown SKU"):
        load_generator_config(path)


def test_config_rejects_bad_event_target(tmp_path):
    def mutate(r):
        r["events"]["reference"][0]["targets"] = ["NOPE"]
    with pytest.raises(ConfigError, match="invalid targets"):
        load_generator_config(_write_cfg(tmp_path, mutate))


def test_weeks_override_clips_permanent_steps(gen_cfg):
    short = load_generator_config(GEN_CONFIG, weeks=150)
    steps = [e for e in short.events.reference if e.shape == "step"]
    assert steps and all(e.week_end == 150 for e in steps)
    assert all(e.week_end <= 150 for e in short.events.reference)
