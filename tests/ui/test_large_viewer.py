"""Phase 0e: the viewer export and the realism report on the larger network (data_large/seed_0)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from hgwm.data.loader import load_dataset
from hgwm.ui.export import export_dataset

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "data_large" / "seed_0"
pytestmark = pytest.mark.skipif(not (SEED / "tx_allocation.csv").exists(), reason="data_large not generated")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ds():
    return load_dataset(SEED)


def test_export_lists_every_part_of_a_supplier(ds):
    view = export_dataset(ds, "data_large/seed_0")
    assert view["suppliers"]["S4"]["skus"] == ["D", "L"] and len(view["skus"]) == 33
    po = ds.table("tx_purchase_orders")
    gr = ds.table("tx_goods_receipts").set_index("po_id")["week_received"]
    cost = ds.table("mdm_skus").set_index("sku")["unit_cost"]
    week = 100
    open_ = po[(po["supplier"] == "S4") & (po["week_placed"] <= week)
               & (po["po_id"].map(gr).fillna(10 ** 6) > week)]
    expected = float((open_["qty_ordered"] * open_["sku"].map(cost)).sum())
    assert view["suppliers"]["S4"]["series"]["open_value"][week - 1] == pytest.approx(expected)


def test_realism_report_meets_the_targets(ds):
    mod = _script("realism_report")
    rep = mod.seed_report(SEED)
    checks = mod.check(rep)
    assert rep["items"] == 33 and rep["finished"] == 10
    assert set(rep["multi_part_suppliers"]) == {"S4", "S5", "S6"}
    assert checks["every_shared_part_binds"] and checks["every_line_binds"]
    for name in ("util_peak_p95", "fill_rate", "supplier_otif", "forecast_accuracy_1wk", "rationed_share"):
        assert checks[name], (name, rep[name])
