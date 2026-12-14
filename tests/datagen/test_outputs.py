"""Written files honour the data contract, and Phase 1 runs cleanly on them."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from hgwm.data.etl import build_panels
from hgwm.data.loader import OPTIONAL_TABLES, REQUIRED_TABLES, load_dataset
from hgwm.datagen.writers import write_tables
from hgwm.graph.build_graph import build_static_graph, compare_with_gnn_edges
from hgwm.graph.features import bom_children, bom_explode

PILOT = Path(__file__).resolve().parents[2] / "data" / "pilot"


@pytest.fixture(scope="module")
def written(tmp_path_factory, seed_out):
    out = tmp_path_factory.mktemp(f"seed_{seed_out.seed}")
    write_tables(seed_out.tables, seed_out.manifest, out)
    return out


def test_pilot_columns_kept_in_order(written):
    """Every pilot file keeps its columns, in order; new columns are only appended."""
    if not PILOT.exists():
        pytest.skip("pilot dataset not available for comparison")
    for path in sorted(PILOT.glob("*.csv")):
        theirs = pd.read_csv(path, nrows=0).columns.tolist()
        ours = pd.read_csv(written / path.name, nrows=0).columns.tolist()
        assert ours[:len(theirs)] == theirs, path.name


def test_all_contract_tables_present(written):
    for name in list(REQUIRED_TABLES) + list(OPTIONAL_TABLES) + ["events_ground_truth"]:
        assert (written / f"{name}.csv").exists(), name
    assert (written / "manifest.json").exists()


@pytest.fixture(scope="module")
def phase1(written, schema):
    ds = load_dataset(written)
    graph = build_static_graph(ds, schema)
    return ds, graph, build_panels(ds, graph, schema)


def test_phase1_runs_clean_on_generated_data(phase1):
    ds, graph, panels = phase1
    assert {t: len(v) for t, v in graph.node_ids.items()} == {"ns": 7, "res": 2, "sup": 3, "dem": 2}
    assert compare_with_gnn_edges(graph, ds.table("gnn_edges")).empty
    assert bom_explode("A", bom_children(ds.table("mdm_bom"))) == {"C": 1, "D": 1, "E": 1, "F": 1, "G": 3}
    assert panels.reconciliation.empty, panels.reconciliation.groupby("check").size().to_dict()
    for panel in panels.by_type.values():
        assert not panel.isna().any().any()


def test_distance_to_binding_tracks_busy_lines(phase1, schema):
    res = phase1[2].by_type["res"]
    busy = res.utilization >= schema.features.binding_utilization
    assert busy.any()
    assert ((res.dist_to_binding == 0) == busy).all()


MIN_VISIBLE_SPIKE = 0.30   # weekly demand noise is ~45%, so smaller spikes hide in the noise


def test_cover_falls_in_unannounced_demand_spikes(phase1, seed_out):
    """Announced spikes are partly built ahead, so only visible surprises must drain cover."""
    ns = phase1[2].by_type["ns"]
    outcomes = []
    for e in seed_out.events:
        if (e.type in ("demand_spike", "tender_pulse") and e.week_start >= 5 and not e.announced_weeks
                and e.magnitude >= MIN_VISIBLE_SPIKE):
            for s in e.targets:
                cover = ns[ns.node_id == f"ns_{s}"].set_index("week").cover_weeks
                outcomes.append(cover.loc[e.week_start:e.week_end].mean()
                                < cover.loc[e.week_start - 4:e.week_start - 1].mean())
    assert outcomes and sum(outcomes) / len(outcomes) >= 0.75


def test_fill_rate_falls_in_supply_shortages(phase1, seed_out):
    sup = phase1[2].by_type["sup"]
    checked = 0
    for e in seed_out.events:
        if e.type != "supply_short":
            continue
        for s in e.targets:
            fill = sup[sup.node_id == f"sup_{s}"].set_index("week").fill_rate_trailing
            if not fill.empty:
                assert fill.loc[e.week_start:e.week_end + 6].min() <= e.magnitude + 0.15
                checked += 1
    assert checked >= 1
