"""Shared fixtures: network schema, the old pilot dataset and the reference synthetic seed."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "pilot"
SCHEMA_PATH = ROOT / "config" / "network.yaml"
SEED0_DIR = ROOT / "data" / "seed_0"
SPLITS_PATH = ROOT / "config" / "splits.yaml"


@pytest.fixture(scope="session")
def pilot_dir() -> Path:
    if not (PILOT_DIR / "mdm_skus.csv").exists():
        pytest.skip(f"pilot dataset not found in {PILOT_DIR}")
    return PILOT_DIR


@pytest.fixture(scope="session")
def schema():
    from hgwm.graph.schema import load_schema

    return load_schema(SCHEMA_PATH)


@pytest.fixture(scope="session")
def dataset(pilot_dir):
    from hgwm.data.loader import load_dataset

    return load_dataset(pilot_dir)


@pytest.fixture(scope="session")
def graph(dataset, schema):
    from hgwm.graph.build_graph import build_static_graph

    return build_static_graph(dataset, schema)


@pytest.fixture(scope="session")
def panels(dataset, graph, schema):
    from hgwm.data.etl import build_panels

    return build_panels(dataset, graph, schema)

@pytest.fixture(scope="session")
def seed_ds():
    from hgwm.data.loader import load_dataset

    if not (SEED0_DIR / "tx_allocation.csv").exists():
        pytest.skip(f"synthetic seed not found in {SEED0_DIR}; run scripts/gen_synthetic.py")
    return load_dataset(SEED0_DIR)


@pytest.fixture(scope="session")
def seed_graph(seed_ds, schema):
    from hgwm.graph.build_graph import build_static_graph

    return build_static_graph(seed_ds, schema)


@pytest.fixture(scope="session")
def seed_tensors(seed_ds, seed_graph, schema):
    from hgwm.data.etl import build_panels
    from hgwm.graph.snapshots import build_graph_tensors

    return build_graph_tensors(seed_graph, build_panels(seed_ds, seed_graph, schema), schema)


@pytest.fixture(scope="session")
def seed_triples(seed_ds, seed_graph, schema, seed_tensors):
    from hgwm.data.triples import build_triples

    return build_triples(seed_ds, seed_graph, schema, seed_tensors)


@pytest.fixture(scope="session")
def split_cfg():
    from hgwm.data.splits import load_split_config

    return load_split_config(SPLITS_PATH)
