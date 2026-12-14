"""Loader: reads every required table and fails fast on bad input."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

from hgwm.data.loader import (
    REQUIRED_TABLES,
    DatasetError,
    load_dataset,
    load_ground_truth,
)


def test_loads_all_required_tables(dataset):
    for name in REQUIRED_TABLES:
        assert dataset.has(name)
        assert not dataset.table(name).empty


def test_weeks_are_contiguous(dataset):
    weeks = dataset.weeks
    assert weeks[0] == 1
    assert list(weeks) == list(range(1, len(weeks) + 1))


def test_ground_truth_is_not_part_of_model_inputs(dataset, pilot_dir):
    assert not dataset.has("events_ground_truth")
    assert len(load_ground_truth(pilot_dir)) > 0


def _copy(pilot_dir, tmp_path):
    dst = tmp_path / "ds"
    shutil.copytree(pilot_dir, dst)
    return dst


def test_missing_required_file_raises(pilot_dir, tmp_path):
    dst = _copy(pilot_dir, tmp_path)
    (dst / "tx_demand.csv").unlink()
    with pytest.raises(DatasetError, match="tx_demand.csv"):
        load_dataset(dst)


def test_missing_column_raises(pilot_dir, tmp_path):
    dst = _copy(pilot_dir, tmp_path)
    df = pd.read_csv(dst / "mdm_bom.csv").drop(columns=["qty_per"])
    df.to_csv(dst / "mdm_bom.csv", index=False)
    with pytest.raises(DatasetError, match="qty_per"):
        load_dataset(dst)


def test_bom_with_unknown_sku_raises(pilot_dir, tmp_path):
    dst = _copy(pilot_dir, tmp_path)
    df = pd.read_csv(dst / "mdm_bom.csv")
    bad = pd.concat([df, pd.DataFrame([{"parent_sku": "A", "child_sku": "ZZ", "qty_per": 1}])])
    bad.to_csv(dst / "mdm_bom.csv", index=False)
    with pytest.raises(DatasetError, match="ZZ"):
        load_dataset(dst)


def test_negative_quantity_raises(pilot_dir, tmp_path):
    dst = _copy(pilot_dir, tmp_path)
    df = pd.read_csv(dst / "tx_inventory.csv")
    df.loc[0, "on_hand"] = -5
    df.to_csv(dst / "tx_inventory.csv", index=False)
    with pytest.raises(DatasetError, match="negative"):
        load_dataset(dst)
