"""Phase 6E test A: operators and encoder see only what a planner knew at the start of the week."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
import torch

from hgwm.data.loader import PilotDataset
from hgwm.encoder.normalize import HIDDEN, fit_scaler, state_weeks_for_split
from hgwm.graph.schema import SUP
from hgwm.operators.features import OperatorContext
from hgwm.operators.history import operator_tables
from hgwm.operators.known import (
    RECORD_FEATURES,
    KnownTables,
    receipts_table,
    supplier_record_book,
    supplier_record_table,
)
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.network import build_wm_network

ROOT = Path(__file__).resolve().parents[2]
HIDDEN_SUP = ("otif", "availability")


@pytest.fixture(scope="module")
def ctx(seed_ds, seed_graph):
    net = build_wm_network(seed_graph)
    return OperatorContext.build(net, seed_ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())


def _garbled_tensors(tensors):
    names = list(tensors.feature_names[SUP])
    x = dict(tensors.x)
    sup = x[SUP].copy()
    for c in HIDDEN_SUP:
        sup[..., names.index(c)] = np.random.default_rng(0).random(sup.shape[:-1]) * 5 - 2
    x[SUP] = sup
    return replace(tensors, x=MappingProxyType(x))


def _garbled_dataset(ds: PilotDataset) -> PilotDataset:
    perf = ds.table("tx_supplier_performance").assign(otif=0.01, availability=0.02)
    cap = ds.table("tx_capacity")
    cap = cap.assign(available_capacity=np.where(cap["week"] > 1, 1, cap["available_capacity"]))
    return PilotDataset(ds.root, {**ds.tables, "tx_supplier_performance": perf, "tx_capacity": cap})


def test_hidden_values_never_reach_an_operator_input(seed_tensors, seed_triples, seed_ds, schema, ctx):
    """Garble the true OTIF / availability and the real capacity: no feature changes."""
    clean = operator_tables(seed_tensors, seed_triples, ctx, schema, KnownTables.from_dataset(seed_ds))
    dirty = operator_tables(_garbled_tensors(seed_tensors), seed_triples, ctx, schema,
                            KnownTables.from_dataset(_garbled_dataset(seed_ds)))
    for attr in ("allocation", "production", "yield_", "lead_time"):
        a, b = getattr(clean, attr), getattr(dirty, attr)
        cols = [c for c in a.columns if c not in ("week", "sku", "po_id")]
        pd.testing.assert_frame_equal(a[cols], b[cols], obj=attr)


def test_hidden_values_never_reach_the_encoder(seed_tensors, split_cfg):
    weeks = state_weeks_for_split(split_cfg, "train")
    scaler = fit_scaler(seed_tensors, weeks)
    names = list(seed_tensors.feature_names[SUP])
    assert [scaler.scales[SUP][names.index(c)].kind for c in HIDDEN_SUP] == [HIDDEN, HIDDEN]
    dirty = _garbled_tensors(seed_tensors)
    np.testing.assert_array_equal(scaler.transform(SUP, seed_tensors.x[SUP]), scaler.transform(SUP, dirty.x[SUP]))
    np.testing.assert_array_equal(fit_scaler(dirty, weeks).transform(SUP, dirty.x[SUP]),
                                  scaler.transform(SUP, seed_tensors.x[SUP]))
    t = torch.from_numpy(np.asarray(dirty.x[SUP][5], dtype=np.float64))
    assert (scaler.transform_torch(SUP, t)[:, [names.index(c) for c in HIDDEN_SUP]] == 0).all()
    assert (scaler.column_transform(SUP, "otif", np.array([0.3, 0.9])) == 0).all()


def test_known_capacity_differs_only_in_a_breakdowns_first_week(seed_ds):
    known = KnownTables.from_dataset(seed_ds).capacity
    actual = seed_ds.table("tx_capacity")[["week", "line", "available_capacity"]]
    m = known.merge(actual, on=["week", "line"])
    diff = m[m["known_capacity"] != m["available_capacity"]]
    assert 0 < len(diff) < 0.03 * len(m)
    assert (diff["known_capacity"] > diff["available_capacity"]).all()        # the breakdown was not expected
    starts = set(pd.read_csv(ROOT / "data" / "seed_0" / "events_ground_truth.csv")
                 .query("type == 'line_outage'")["week_start"])
    assert set(diff["week"]) <= starts
    assert known["known_outage_share"].between(0, 1).all()


def test_supplier_record_from_book_equals_history(seed_ds, seed_tensors, schema):
    """The rollout's record (from its order book) equals the record the training rows used."""
    world = HistoryWorld(seed_ds, seed_tensors, schema, customer_patience(ROOT / "config" / "data_gen.yaml"))
    sups = [world.graph.key_of[n] for n in seed_tensors.node_ids[SUP]]
    table = supplier_record_table(receipts_table(seed_ds), sups, seed_ds.weeks).set_index(["week", "supplier"])
    for week in list(seed_ds.weeks)[::3]:
        state = world.state_at(week)
        got = supplier_record_book(state.book, week, world.rc.supplier_matrix, world.rc.po_rows)
        ref = torch.tensor(table.loc[week].loc[sups, list(RECORD_FEATURES)].to_numpy(float))
        torch.testing.assert_close(got, ref, rtol=0, atol=1e-9)


def test_record_falls_back_to_13_weeks_then_neutral():
    rec = pd.DataFrame({"supplier": ["S"] * 2, "week_received": [10, 20], "ordered": [100.0, 100.0],
                        "received": [80.0, 100.0], "promised": [8.0, 20.0], "on_time": [0.0, 1.0]})
    t = supplier_record_table(rec, ["S"], [5, 12, 20, 40]).set_index("week")
    assert tuple(t.loc[5, list(RECORD_FEATURES)]) == (1.0, 1.0, 0.0, 1.0, 1.0, 0.0)       # nothing yet: neutral
    assert tuple(t.loc[12, list(RECORD_FEATURES)]) == (0.0, 0.8, 2.0, 0.0, 0.8, 2.0)
    assert tuple(t.loc[20, ["on_time_4w", "on_time_13w"]]) == (1.0, 0.5)                   # 4 weeks: only week 20
    assert tuple(t.loc[40, list(RECORD_FEATURES)]) == (1.0, 1.0, 0.0, 1.0, 1.0, 0.0)


def test_known_tables_errors(seed_ds):
    k = KnownTables.from_dataset(seed_ds)
    with pytest.raises(KeyError):
        k.record_at(9999, "S1")
    with pytest.raises(KeyError):
        k.capacity_at(9999, ("Line1",))
    assert k.record_at(100, "S1").shape == (len(RECORD_FEATURES),)
