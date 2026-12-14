"""Decision examples for the behavior prior (precedent retrieval). [DOC §6.2, Phase 10]

One row per week k: the situation the planner faced at the start of week k
(state at the close of k-1 plus what was known about week k and beyond), the
actions actually taken in week k, scale factors so a retrieved action can be
rescaled to today's volumes, and provenance (dataset, week, fiscal period).

Column naming: state__<sku>__<field>, ctx__<key>__<field>, action__<sku>__<action>,
scale__<key>. Nothing realised in week k appears outside the action columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.data.periods import week_periods
from hgwm.data.triples import TrainingTriples
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import NS, RES, SUP
from hgwm.graph.snapshots import GraphTensors

STATE_FIELDS = ("on_hand", "backlog", "pipeline_open_qty", "safety_stock", "cover_weeks")
FORECAST_HORIZONS = (1, 4, 13)        # summed forecast for the next h weeks


def build_decisions(ds: PilotDataset, graph: StaticGraph, tensors: GraphTensors,
                    triples: TrainingTriples, dataset_name: str) -> pd.DataFrame:
    weeks = list(triples.example_weeks)
    frames = [
        _provenance(ds, weeks, dataset_name),
        _state(tensors, graph, weeks),
        _context(ds, graph, tensors, weeks),
        _actions(triples, graph),
    ]
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="week", how="left", validate="one_to_one")
    return _add_scale(out, ds).reset_index(drop=True)


def _provenance(ds: PilotDataset, weeks: list[int], name: str) -> pd.DataFrame:
    periods = week_periods(ds, weeks)
    periods.insert(0, "dataset", name)
    return periods


def _state(tensors: GraphTensors, graph: StaticGraph, weeks: list[int]) -> pd.DataFrame:
    """Close of week k-1, per SKU (stock positions) and per line (utilization)."""
    rows = []
    ns_names, res_names = tensors.feature_names[NS], tensors.feature_names[RES]
    for k in weeks:
        prev = tensors.week_position(k - 1)
        row = {"week": k}
        for i, nid in enumerate(tensors.node_ids[NS]):
            for f in STATE_FIELDS:
                row[f"state__{graph.key_of[nid]}__{f}"] = float(tensors.x[NS][prev, i, ns_names.index(f)])
        for i, nid in enumerate(tensors.node_ids[RES]):
            row[f"state__{graph.key_of[nid]}__utilization"] = float(
                tensors.x[RES][prev, i, res_names.index("utilization")])
        rows.append(row)
    return pd.DataFrame(rows)


def _context(ds: PilotDataset, graph: StaticGraph, tensors: GraphTensors,
             weeks: list[int]) -> pd.DataFrame:
    """Known at the start of week k: forecasts ahead, available capacity, quoted lead times."""
    out = _forecast_context(ds, weeks)
    res_names, sup_names = tensors.feature_names[RES], tensors.feature_names[SUP]
    rows = []
    for k in weeks:
        cur = tensors.week_position(k)
        row = {"week": k}
        for i, nid in enumerate(tensors.node_ids[RES]):
            row[f"ctx__{graph.key_of[nid]}__available_capacity"] = float(
                tensors.x[RES][cur, i, res_names.index("available_capacity")])
        for i, nid in enumerate(tensors.node_ids[SUP]):
            row[f"ctx__{graph.key_of[nid]}__quoted_lt_wk"] = float(
                tensors.x[SUP][cur, i, sup_names.index("quoted_lt_wk")])
        rows.append(row)
    return out.merge(pd.DataFrame(rows), on="week")


def _forecast_context(ds: PilotDataset, weeks: list[int]) -> pd.DataFrame:
    """Sum of the forecasts made at the close of k-1 for weeks k .. k+h-1."""
    demand = ds.table("tx_demand")
    finished = sorted(demand["sku"].unique())
    if ds.has("tx_forecast_snapshots"):
        snaps = ds.table("tx_forecast_snapshots")
        snaps = snaps.assign(week=snaps["week_made"] + 1)          # made at close of k-1
    else:                                                          # only 1-week-ahead known
        snaps = demand.assign(week_made=demand["week"] - 1, target_week=demand["week"], lag=1)
    out = pd.DataFrame({"week": weeks})
    for h in FORECAST_HORIZONS:
        part = snaps[snaps["lag"] <= h].groupby(["week", "sku"])["forecast"].sum().unstack("sku")
        part = part.reindex(index=weeks, columns=finished).fillna(0.0)
        part.columns = [f"ctx__{s}__forecast_next{h}" for s in part.columns]
        out = out.merge(part.rename_axis("week").reset_index(), on="week", how="left")
    return out


def _actions(triples: TrainingTriples, graph: StaticGraph) -> pd.DataFrame:
    acts = triples.actions.assign(col=lambda d: "action__" + d["sku"] + "__" + d["action"])
    return acts.pivot(index="week", columns="col", values="value").reset_index().rename_axis(columns=None)


def _add_scale(out: pd.DataFrame, ds: PilotDataset) -> pd.DataFrame:
    """Weekly forecast volume (next 4 weeks / 4) per finished SKU and in total."""
    finished = sorted(ds.table("tx_demand")["sku"].unique())
    cols = {s: f"ctx__{s}__forecast_next4" for s in finished}
    scale = {f"scale__{s}": out[c] / 4.0 for s, c in cols.items()}
    scale["scale__total"] = sum(scale.values())
    frame = pd.DataFrame(scale).clip(lower=1e-6)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("non-finite scale factors")
    return pd.concat([out, frame], axis=1)
