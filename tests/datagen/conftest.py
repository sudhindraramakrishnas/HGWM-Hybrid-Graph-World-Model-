"""Fixtures: generator config, calibration and two generated seeds (reference + random)."""
from __future__ import annotations

from pathlib import Path

import pytest

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import load_generator_config
from hgwm.datagen.generate import generate_seed

ROOT = Path(__file__).resolve().parents[2]
GEN_CONFIG = ROOT / "config" / "data_gen.yaml"
CALIBRATION = ROOT / "config" / "shakti_calibration.yaml"


@pytest.fixture(scope="session")
def gen_cfg():
    return load_generator_config(GEN_CONFIG)


@pytest.fixture(scope="session")
def calib(gen_cfg):
    return load_calibration(CALIBRATION, gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)


@pytest.fixture(scope="session")
def seed0(gen_cfg, calib):
    return generate_seed(gen_cfg, calib, 0)


@pytest.fixture(scope="session")
def seed1(gen_cfg, calib):
    return generate_seed(gen_cfg, calib, 1)


@pytest.fixture(scope="session", params=[0, 1], ids=["reference", "random"])
def seed_out(request, seed0, seed1):
    return {0: seed0, 1: seed1}[request.param]
