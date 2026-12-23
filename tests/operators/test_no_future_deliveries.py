"""True delivery dates must not reach the delay operator: scramble every delivery outcome after a cut
week (and the generator's hidden supplier values in all weeks), rebuild everything the models read,
and require identical inputs for every order placed up to the week after the cut."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hgwm.data.etl import build_panels
from hgwm.data.loader import load_dataset
from hgwm.encoder.history_summary import compact_history
from hgwm.encoder.normalize import FeatureScaler
from hgwm.graph.build_graph import build_static_graph
from hgwm.graph.schema import load_schema
from hgwm.graph.snapshots import build_graph_tensors
from hgwm.operators.conditions import build_conditions
from hgwm.operators.known import RECORD_FEATURES, KnownTables
from hgwm.transition import history
from hgwm.transition.week import bookkeeping_step
from hgwm.transition.history import HistoryWorld, customer_patience

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_large" / "seed_0"                       # a training dataset
SCALER = ROOT / "artifacts" / "outlook_6g_pretrain" / "scaler_world.json"
CUT = 150
pytestmark = pytest.mark.skipif(not (DATA.is_dir() and SCALER.exists()), reason="needs the large data and models")


def _scramble(ds, cut: int):
    rng = np.random.default_rng(0)
    gr = ds.table("tx_goods_receipts").copy()
    fut = (gr["week_received"] > cut).to_numpy()
    n = int(fut.sum())
    new = cut + 1 + rng.integers(0, 60, n)
    placed = ds.table("tx_purchase_orders").set_index("po_id")["week_placed"].reindex(gr.loc[fut, "po_id"]).to_numpy()
    new = np.maximum(new, placed)
    gr.loc[fut, "week_received"], gr.loc[fut, "actual_week"] = new, new
    gr.loc[fut, "qty_received"] = (gr.loc[fut, "qty_ordered"].to_numpy() * rng.uniform(0.1, 1, n)).astype(int)
    gr.loc[fut, "otif_flag"] = rng.integers(0, 2, n)
    ex = ds.table("tx_expedites").copy()
    open_ = ex["po_id"].isin(set(gr.loc[fut, "po_id"])).to_numpy()
    wk = ex.loc[open_, "week"].to_numpy()                     # the replay allows at most 16 weeks out
    ex.loc[open_, "old_arrival_week"] = np.clip(wk + rng.integers(1, 17, int(open_.sum())), cut + 2, None)
    ex.loc[open_, "old_arrival_week"] = np.minimum(ex.loc[open_, "old_arrival_week"].to_numpy(), wk + 16)
    ex.loc[open_, "new_arrival_week"] = ex.loc[open_, "old_arrival_week"] - 1
    perf = ds.table("tx_supplier_performance").copy()
    perf["otif"], perf["availability"] = rng.random(len(perf)), rng.random(len(perf))
    pipe = ds.table("tx_pipeline").copy()
    pipe["in_transit_qty"] = rng.integers(0, 10_000, len(pipe))
    assert n > 100 and open_.any()
    return replace(ds, tables={**ds.tables, "tx_goods_receipts": gr, "tx_expedites": ex,
                               "tx_supplier_performance": perf, "tx_pipeline": pipe})


def _replay_to_cut(replay):
    state, out = replay.opening_state(), []
    for t in (w for w in replay.weeks if w <= CUT):
        state, flows = bookkeeping_step(state, replay.inputs(t), replay.net)
        out.append((t, state, flows))
    return out


def _inputs(ds, schema, scaler):
    graph = build_static_graph(ds, schema)
    tensors = build_graph_tensors(graph, build_panels(ds, graph, schema), schema)
    rich = compact_history(tensors, ds, schema)
    known = KnownTables.from_dataset(ds)
    return tensors, rich, {t: scaler.transform(t, rich.x[t]) for t in rich.x}, build_conditions(ds, rich, schema, known), known


def test_delivery_outcomes_after_the_cut_change_no_model_input(monkeypatch):
    schema, ds = load_schema(ROOT / "config" / "network.yaml"), load_dataset(DATA)
    bad, scaler = _scramble(ds, CUT), FeatureScaler.load(SCALER)
    (t0, r0, x0, c0, k0), (t1, _, x1, c1, k1) = (_inputs(d, schema, scaler) for d in (ds, bad))
    now = np.asarray(r0.weeks) <= CUT                         # state weeks; row w serves orders placed in w + 1
    for t in x0:
        diff = np.abs(x0[t][now] - x1[t][now]).max(axis=(0, 1))
        assert not diff.any(), f"{t}: {[r0.feature_names[t][j] for j in np.flatnonzero(diff)]}"
        if t in c0.cond:
            np.testing.assert_array_equal(c0.cond[t][now], c1.cond[t][now])
    np.testing.assert_array_equal(c0.cond_global[now], c1.cond_global[now])
    a, b = (k.record[k.record["week"] <= CUT][list(RECORD_FEATURES)].to_numpy() for k in (k0, k1))
    np.testing.assert_array_equal(a, b)                       # features-only: the delivery record
    later = ~now                                              # the scramble is visible once it is past
    assert any(np.abs(x0[t][later] - x1[t][later]).max() > 0 for t in x0)

    # scrambled deliveries make later weeks physically impossible, so the books are replayed to the cut only
    monkeypatch.setattr(history, "run_replay", _replay_to_cut)
    patience = customer_patience(ROOT / "config" / "data_gen_large.yaml")
    s0, s1 = (HistoryWorld(d, t, schema, patience).state_at(CUT, known_only=True) for d, t in ((ds, t0), (bad, t1)))
    open_ = s0.book.open_at(CUT)
    assert torch.equal(open_, s1.book.open_at(CUT)) and bool(open_.any())
    for f in ("qty", "promised", "arrival", "delivered"):     # what a rollout starts from
        assert torch.equal(getattr(s0.book, f)[open_], getattr(s1.book, f)[open_]), f
