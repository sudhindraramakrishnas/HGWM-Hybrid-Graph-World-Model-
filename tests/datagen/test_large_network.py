"""Phase 0e: one pump maker's larger fixed network (data v3).

Multi-part suppliers, hidden sub-suppliers, event groups, joint rationing across lines,
and the 7-item reference regenerating unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import GeneratorConfig, load_generator_config
from hgwm.datagen.generate import generate_seed
from hgwm.datagen.state import build_network

ROOT = Path(__file__).resolve().parents[2]
LARGE = ROOT / "config" / "data_gen_large.yaml"
WEEKS = 80


def _calib(cfg):
    return load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                            cfg.demand.residual_damping)


@pytest.fixture(scope="module")
def large():
    cfg = load_generator_config(LARGE, weeks=WEEKS)
    return cfg, generate_seed(cfg, _calib(cfg), 3)


# --------------------------------------------------------------------------- config

def test_network_size_and_groups():
    cfg = load_generator_config(LARGE)
    net = cfg.network
    assert (len(net.finished), len(net.made) - len(net.finished), len(net.bought), len(net.lines)) == (10, 8, 15, 4)
    assert len([s for s in net.suppliers.values() if s.parts]) == 12
    assert {k for k, s in net.suppliers.items() if len(s.parts) > 1} == {"S4", "S5", "S6"}
    covid = next(e for e in cfg.events.reference if e.description.startswith("COVID second wave: farm"))
    assert covid.targets == ("A", "A2", "A3", "A4", "A5", "A6")                      # group expanded
    spikes = next(r for r in cfg.events.random if r.type == "demand_spike")
    assert ("A", "A2", "A3", "A4", "A5", "A6", "B", "B2", "B3", "B4") in spikes.targets


def test_line_groups_ration_assembly_and_parts_lines_together():
    net = build_network(load_generator_config(LARGE))
    assert net.line_groups == (("Line1", "Line3"), ("Line2", "Line4"))
    ref = build_network(load_generator_config(ROOT / "config" / "data_gen.yaml"))
    assert ref.line_groups == (("Line1",), ("Line2",))


def test_supplier_config_is_validated():
    raw = load_generator_config(LARGE).model_dump(by_alias=True)
    raw["network"]["suppliers"]["S5"]["supplies"] = ("E", "E2", "G")       # G is sourced from S1
    with pytest.raises(ValueError, match="sourced elsewhere"):
        GeneratorConfig.model_validate(raw)
    raw = load_generator_config(LARGE).model_dump(by_alias=True)
    raw["network"]["suppliers"]["S5"]["supplies_sku"] = "E"
    with pytest.raises(ValueError, match="not both"):
        GeneratorConfig.model_validate(raw)
    raw = load_generator_config(LARGE).model_dump(by_alias=True)
    raw["subsuppliers"][0]["feeds"] = ("S1", "S99")
    with pytest.raises(ValueError, match="subsupplier"):
        GeneratorConfig.model_validate(raw)


# --------------------------------------------------------------------------- generated data

def test_multi_part_suppliers_in_master_data_and_graph(large):
    _, out = large
    sup = out.tables["mdm_suppliers"]
    assert sorted(sup.loc[sup["supplier"] == "S4", "supplies_sku"]) == ["D", "L"]
    edges = out.tables["gnn_edges"]
    supplies = set(map(tuple, edges.loc[edges["relation"] == "supplies", ["src_node", "dst_node"]].to_numpy()))
    assert {("sup_S4", "ns_D"), ("sup_S4", "ns_L"), ("sup_S6", "ns_R1"), ("sup_S6", "ns_R2")} <= supplies
    po = out.tables["tx_purchase_orders"]
    assert set(po.loc[po["supplier"] == "S5", "sku"]) == {"E", "E2"}


def test_sub_supplier_episodes_cascade_and_stay_unpublished(large):
    cfg, out = large
    ep = out.tables["diagnostics_subtier"]
    assert set(ep["source"]) == {"Steel billet mill", "Copper rod mill"}
    lo, hi = cfg.subsuppliers[0].lag_weeks
    for (_, level), g in ep.groupby(["source", "otif"]):
        starts = g["week_start"].to_numpy()
        assert (np.diff(starts) >= lo).all() and (np.diff(starts) <= hi).all()        # feeds hit in order
    steel = ep[ep["source"] == "Steel billet mill"]
    assert set(steel["supplier"]) == {"S1", "S7", "S4"}
    off = cfg.model_copy(update={"subsuppliers": ()})
    plain = generate_seed(off, _calib(off), 3)
    for name in ("tx_supplier_performance", "events_ground_truth", "tx_demand"):
        pd.testing.assert_frame_equal(out.tables[name], plain.tables[name], obj=name)   # nothing published changes
    assert "diagnostics_subtier" not in plain.tables


def test_shared_parts_are_rationed_across_lines(large):
    _, out = large
    alloc = out.tables["tx_allocation"]
    cut = alloc[(alloc["allocated"] < alloc["requested"]) & ~alloc["limiting_material"].isin(["", "capacity"])
                & alloc["limiting_material"].notna()]
    both = cut.groupby(["week", "limiting_material"])["line"].nunique()
    assert (both > 1).any()                    # one shortage cut pumps on both assembly lines in the same week
    led = out.tables["tx_ledger"]
    assert (led["closing"] >= 0).all()
    assert (led["opening"] + led["receipts"] + led["produced"] - led["consumed"] - led["shipped"]
            == led["closing"]).all()


def test_reference_network_regenerates_unchanged():
    """The 7-item data on disk must still be what the generator makes (joint rationing = per line there)."""
    data = ROOT / "data" / "seed_0"
    if not (data / "tx_allocation.csv").exists():
        pytest.skip("7-item seed 0 not generated")
    cfg = load_generator_config(ROOT / "config" / "data_gen.yaml")
    out = generate_seed(cfg, _calib(cfg), 0)
    for name in ("tx_allocation", "tx_ledger", "tx_purchase_orders", "mdm_suppliers", "gnn_edges"):
        disk = pd.read_csv(data / f"{name}.csv", keep_default_na=False)
        mine = out.tables[name].astype(str).replace({"nan": "", "None": ""})
        pd.testing.assert_frame_equal(mine.reset_index(drop=True), disk.astype(str), check_dtype=False, obj=name)
