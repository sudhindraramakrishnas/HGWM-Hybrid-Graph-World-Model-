"""Training triples (state_{k-1}, actions_k, exogenous_k) -> realised_k, state_k. [DOC §5.1, §5.5]

Timing convention: example k = state at the close of week k-1 (start of week k)
+ the actions taken in week k + the week-k values known at the start of week k
(see feature_roles) -> what week k realised + the state at the close of week k.
Weeks 2..T give T-1 examples per dataset.

State and exogenous inputs are NOT copied: they are slices of the graph tensors
(`example_inputs`). This module adds what the tensors do not hold — actions,
bookkeeping inputs, operator labels and next-state targets.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd

from hgwm.data import feature_roles as fr
from hgwm.data.labels import lead_time_labels, production_labels
from hgwm.data.loader import DatasetError, PilotDataset
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import NS, RES, NetworkSchema
from hgwm.graph.snapshots import GraphTensors

PRODUCTION_PLAN, ORDER_QTY, EXPEDITE_QTY = "production_plan", "order_qty", "expedite_qty"
ACTIONS = (PRODUCTION_PLAN, ORDER_QTY, EXPEDITE_QTY)
BOOKKEEPING = ("opening", "receipts", "produced", "consumed", "shipped", "closing")
_TABLES = ("actions", "bookkeeping", "capacity", "labels_production", "labels_lead_time", "next_state")
_INDEX_FILE = "index.json"
REQUIRED_TABLES = ("tx_allocation", "tx_ledger")


@dataclass(frozen=True)
class TrainingTriples:
    example_weeks: tuple[int, ...]
    exogenous_columns: Mapping[str, tuple[str, ...]]   # node type (+ "global") -> week-k inputs
    next_state_columns: tuple[str, ...]
    actions: pd.DataFrame            # week, node_id, sku, action, value
    bookkeeping: pd.DataFrame        # week, node_id, sku, opening .. closing (tx_ledger)
    capacity: pd.DataFrame           # week, node_id, line, nominal / available / overtime capacity
    labels_production: pd.DataFrame  # see labels.production_labels
    labels_lead_time: pd.DataFrame   # see labels.lead_time_labels
    next_state: pd.DataFrame         # week, node_id, state columns at close of week k

    def tables(self) -> dict[str, pd.DataFrame]:
        return {name: getattr(self, name) for name in _TABLES}


def build_triples(ds: PilotDataset, graph: StaticGraph, schema: NetworkSchema,
                  tensors: GraphTensors) -> TrainingTriples:
    missing = [t for t in REQUIRED_TABLES if not ds.has(t)]
    if missing:
        raise DatasetError(f"training triples need {', '.join(f'{t}.csv' for t in missing)} "
                           "(written by the v2 synthetic generator; the old pilot data lacks them)")
    weeks = tuple(int(w) for w in tensors.weeks)
    if len(weeks) < 2:
        raise DatasetError("need at least two weeks to build training triples")
    examples = weeks[1:]
    exo = {t: fr.start_known_columns(t, names) for t, names in tensors.feature_names.items()}
    exo[fr.GLOBAL] = fr.start_known_columns(fr.GLOBAL, tensors.global_feature_names)
    state_cols = tuple(c for c in tensors.feature_names[NS]
                       if fr.role(NS, c) == fr.STATE and c != "safety_stock")
    keep = lambda df: df[df["week"].isin(examples)].reset_index(drop=True)   # noqa: E731
    return TrainingTriples(
        example_weeks=examples,
        exogenous_columns=MappingProxyType(exo),
        next_state_columns=state_cols,
        actions=keep(build_actions(ds, graph, schema, weeks)),
        bookkeeping=keep(_bookkeeping(ds, schema)),
        capacity=keep(_capacity(ds, schema)),
        labels_production=keep(production_labels(ds, graph, schema)),
        labels_lead_time=lead_time_labels(ds, schema).query("week_placed in @examples")
                                                      .reset_index(drop=True),
        next_state=_next_state(tensors, state_cols, examples),
    )


# --------------------------------------------------------------------------- actions

def build_actions(ds: PilotDataset, graph: StaticGraph, schema: NetworkSchema,
                  weeks: tuple[int, ...]) -> pd.DataFrame:
    """Planner actions per week: production plan (made SKUs), orders + expedites (bought SKUs)."""
    skus = ds.table("mdm_skus").set_index("sku")
    made = [s for s in skus.index if skus.at[s, "make_or_buy"] == "make"]
    bought = [s for s in skus.index if skus.at[s, "make_or_buy"] != "make"]
    plan = _weekly_sum(ds.table("tx_allocation") if ds.has("tx_allocation") else
                       ds.table("tx_production").rename(columns={"plan": "requested"}),
                       "week", "requested")
    po = ds.table("tx_purchase_orders")
    orders = _weekly_sum(po, "week_placed", "qty_ordered")
    expedites = (_weekly_sum(ds.table("tx_expedites"), "week", "qty_ordered")
                 if ds.has("tx_expedites") else pd.Series(dtype=float))
    frames = [_grid(weeks, made, PRODUCTION_PLAN, plan),
              _grid(weeks, bought, ORDER_QTY, orders),
              _grid(weeks, bought, EXPEDITE_QTY, expedites)]
    out = pd.concat(frames, ignore_index=True)
    out.insert(1, "node_id", [schema.node_id(NS, s) for s in out["sku"]])
    return out.sort_values(["week", "sku", "action"]).reset_index(drop=True)


def _weekly_sum(df: pd.DataFrame, week_col: str, qty_col: str) -> pd.Series:
    return df.groupby([week_col, "sku"])[qty_col].sum().rename_axis(["week", "sku"]).astype(float)


def _grid(weeks, skus, action: str, values: pd.Series) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([weeks, skus], names=["week", "sku"])
    vals = values.reindex(idx, fill_value=0.0) if len(values) else pd.Series(0.0, index=idx)
    return vals.rename("value").reset_index().assign(action=action)[["week", "sku", "action", "value"]]


def action_matrix(triples: TrainingTriples, node_ids: tuple[str, ...], week: int) -> tuple[np.ndarray, np.ndarray]:
    """[N_ns, len(ACTIONS)] values for one week, plus a mask of applicable entries."""
    acts = triples.actions[triples.actions["week"] == week]
    pos = {nid: i for i, nid in enumerate(node_ids)}
    values = np.zeros((len(node_ids), len(ACTIONS)), dtype=np.float32)
    mask = np.zeros_like(values, dtype=bool)
    for r in acts.itertuples(index=False):
        i, j = pos[r.node_id], ACTIONS.index(r.action)
        values[i, j], mask[i, j] = r.value, True
    return values, mask


# --------------------------------------------------------------------------- bookkeeping + targets

def _bookkeeping(ds: PilotDataset, schema: NetworkSchema) -> pd.DataFrame:
    if not ds.has("tx_ledger"):
        raise DatasetError("tx_ledger.csv is required for bookkeeping inputs")
    led = ds.table("tx_ledger")
    led = led[led["week"] >= 1].copy()
    lhs = led["opening"] + led["receipts"] + led["produced"] - led["consumed"] - led["shipped"]
    if not np.allclose(lhs, led["closing"]):
        raise DatasetError("tx_ledger.csv does not balance (opening + in - out != closing)")
    led.insert(1, "node_id", [schema.node_id(NS, s) for s in led["sku"]])
    return led[["week", "node_id", "sku", *BOOKKEEPING]].sort_values(["week", "sku"]).reset_index(drop=True)


def _capacity(ds: PilotDataset, schema: NetworkSchema) -> pd.DataFrame:
    cap = ds.table("tx_capacity")
    if "available_capacity" not in cap.columns:
        cap = cap.assign(available_capacity=cap["nominal_capacity"])
    if "overtime_capacity" not in cap.columns:
        cap = cap.assign(overtime_capacity=0)
    out = cap[["week", "line", "nominal_capacity", "available_capacity", "overtime_capacity"]].copy()
    out.insert(1, "node_id", [schema.node_id(RES, line) for line in out["line"]])
    return out.sort_values(["week", "line"]).reset_index(drop=True)


def _next_state(tensors: GraphTensors, cols: tuple[str, ...], examples: tuple[int, ...]) -> pd.DataFrame:
    names = tensors.feature_names[NS]
    idx = [names.index(c) for c in cols]
    rows = []
    for k in examples:
        x = tensors.x[NS][tensors.week_position(k)][:, idx]
        rows.append(pd.DataFrame(x, columns=list(cols)).assign(week=k, node_id=list(tensors.node_ids[NS])))
    out = pd.concat(rows, ignore_index=True)
    return out[["week", "node_id", *cols]]


# --------------------------------------------------------------------------- model inputs

def example_inputs(tensors: GraphTensors, triples: TrainingTriples, week: int) -> dict[str, Any]:
    """Inputs of example `week`: full state at week-1 + start-known columns of `week` + actions."""
    if week not in triples.example_weeks:
        raise KeyError(f"week {week} is not an example week")
    prev, cur = tensors.week_position(week - 1), tensors.week_position(week)
    exo = {}
    for node_type, names in tensors.feature_names.items():
        idx = [names.index(c) for c in triples.exogenous_columns[node_type]]
        exo[node_type] = tensors.x[node_type][cur][:, idx]
    g_idx = [tensors.global_feature_names.index(c) for c in triples.exogenous_columns[fr.GLOBAL]]
    actions, mask = action_matrix(triples, tensors.node_ids[NS], week)
    return {
        "week": week,
        "state": {t: arr[prev] for t, arr in tensors.x.items()},
        "state_global": tensors.global_x[prev],
        "exogenous": exo,
        "exogenous_global": tensors.global_x[cur][g_idx],
        "actions": actions,
        "action_mask": mask,
    }


# --------------------------------------------------------------------------- persistence

def save_triples(triples: TrainingTriples, out_dir: str | Path, extra: Mapping[str, Any] | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in triples.tables().items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    index = {
        "example_weeks": list(triples.example_weeks),
        "n_examples": len(triples.example_weeks),
        "exogenous_columns": {t: list(c) for t, c in triples.exogenous_columns.items()},
        "next_state_columns": list(triples.next_state_columns),
        "actions": list(ACTIONS),
        "row_counts": {name: len(df) for name, df in triples.tables().items()},
        **(dict(extra) if extra else {}),
    }
    (out / _INDEX_FILE).write_text(json.dumps(index, indent=2), encoding="utf-8")


def load_triples(out_dir: str | Path) -> TrainingTriples:
    out = Path(out_dir)
    path = out / _INDEX_FILE
    if not path.exists():
        raise FileNotFoundError(f"No training triples in {out}")
    index = json.loads(path.read_text(encoding="utf-8"))
    tables = {name: pd.read_parquet(out / f"{name}.parquet") for name in _TABLES}
    return TrainingTriples(
        example_weeks=tuple(index["example_weeks"]),
        exogenous_columns=MappingProxyType({t: tuple(c) for t, c in index["exogenous_columns"].items()}),
        next_state_columns=tuple(index["next_state_columns"]),
        **tables,
    )
