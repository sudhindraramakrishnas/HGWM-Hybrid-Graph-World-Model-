"""Training tables for the four operators, built from history with the step's own features.

Teacher forcing: each week's operator sees the RECORDED upstream quantities (the
actual allocation feeds production, the actual starts feed yield), exactly as the
one-step training phase of the paper prescribes (§5.3). Inputs are what a planner knew at
the start of the week (Phase 6E): planned capacity and each supplier's delivery record,
never the generator's hidden OTIF / availability. Targets are the ratios
defined in Phase 5; rows whose ratio is undefined (nothing planned / allocated /
started) are left out of that operator's table.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from hgwm.data.splits import SplitConfig
from hgwm.data.triples import PRODUCTION_PLAN, TrainingTriples
from hgwm.graph.schema import NS, NetworkSchema
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    LEADTIME_FEATURES,
    PRODUCTION_FEATURES,
    YIELD_FEATURES,
    OperatorContext,
    allocation_features,
    leadtime_features,
    production_features,
    yield_features,
)
from hgwm.operators.known import RECORD_FEATURES, KnownTables

DTYPE = torch.float64


@dataclass(frozen=True)
class OperatorTables:
    allocation: pd.DataFrame      # target granted_share = allocated / plan
    production: pd.DataFrame      # target throughput = started / allocated
    yield_: pd.DataFrame          # target yield = good / started
    lead_time: pd.DataFrame       # targets delay (wk, before any expedite) and fill = received / ordered


def operator_tables(tensors: GraphTensors, triples: TrainingTriples, ctx: OperatorContext,
                    schema: NetworkSchema, known: KnownTables,
                    splits: SplitConfig | None = None) -> OperatorTables:
    net = ctx.net
    made = [net.skus[i] for i in ctx.made.tolist()]
    labels = triples.labels_production.groupby(["week", "sku"])[["requested", "allocated", "started", "good"]].sum()
    rows_a, rows_p, rows_y = [], [], []
    for k in triples.example_weeks:
        plan, available, capacity, outage = _week_inputs(k, triples, ctx, known)
        lab = labels.loc[k].reindex(made).fillna(0.0)
        alloc = _vector(net, dict(zip(made, lab["allocated"])))
        started = _vector(net, dict(zip(made, lab["started"])))
        fa = allocation_features(plan, available, capacity, ctx).numpy()
        fp = production_features(alloc, plan, capacity, outage, ctx).numpy()
        fy = yield_features(started, capacity, ctx).numpy()
        for r, sku in enumerate(made):
            req, al, st, gd = (float(lab.at[sku, c]) for c in ("requested", "allocated", "started", "good"))
            if req > 0:
                rows_a.append((k, sku, *fa[r], al / req, req, al))
            if al > 0:
                rows_p.append((k, sku, *fp[r], st / al, al, st))
            if st > 0:
                rows_y.append((k, sku, *fy[r], gd / st, st, gd))
    keys = ["week", "sku"]
    tables = OperatorTables(
        allocation=pd.DataFrame(rows_a, columns=[*keys, *ALLOCATION_FEATURES, "granted_share", "plan", "allocated"]),
        production=pd.DataFrame(rows_p, columns=[*keys, *PRODUCTION_FEATURES, "throughput", "allocated", "started"]),
        yield_=pd.DataFrame(rows_y, columns=[*keys, *YIELD_FEATURES, "yield", "started", "good"]),
        lead_time=_lead_time_table(tensors, triples, ctx, known),
    )
    return _with_splits(tables, splits) if splits is not None else tables


def _vector(net, values: dict[str, float]) -> torch.Tensor:
    return torch.tensor([float(values.get(s, 0.0)) for s in net.skus], dtype=DTYPE)


def _week_inputs(k: int, triples: TrainingTriples, ctx: OperatorContext, known: KnownTables):
    """Start-of-week-k quantities: plan, availability (on hand + arrivals), and the capacity and
    stoppage share last week's plan expected (an unplanned breakdown is unknown in its first week)."""
    net = ctx.net
    acts = triples.actions[(triples.actions["week"] == k) & (triples.actions["action"] == PRODUCTION_PLAN)]
    plan = _vector(net, dict(zip(acts["sku"], acts["value"])))
    bk = triples.bookkeeping[triples.bookkeeping["week"] == k].set_index("sku")
    available = _vector(net, (bk["opening"] + bk["receipts"]).to_dict())
    capacity, outage = known.capacity_at(k, net.lines)
    return plan, available, capacity, outage


def _lead_time_table(tensors: GraphTensors, triples: TrainingTriples, ctx: OperatorContext,
                     known: KnownTables) -> pd.DataFrame:
    """One row per received purchase order, with features as known at placement: the quote, the
    supplier's delivery record at the close of the previous week, requirement, freight / fuel."""
    net = ctx.net
    lt = triples.labels_lead_time
    lt = lt[~lt["censored"]]
    ns_names, ns_ids = tensors.feature_names[NS], list(tensors.node_ids[NS])
    record = known.record.set_index(["week", "supplier"])[list(RECORD_FEATURES)]
    schema_ns = {net.skus[i]: ns_ids[i] for i in range(net.n)}
    g_names = tensors.global_feature_names
    bought = [net.skus[i] for i in ctx.bought.tolist()]
    rows = []
    for r in lt.itertuples(index=False):
        k = int(r.week_placed)
        pos = tensors.week_position(k)
        ns = tensors.x[NS][pos, ns_ids.index(schema_ns[r.sku])]
        rec = torch.tensor(record.loc[(k - 1, r.supplier)].to_numpy(float), dtype=DTYPE)
        g = tensors.global_x[pos]
        one = lambda v: _vector(net, {r.sku: v})                                  # noqa: E731
        feats = leadtime_features(
            one(r.qty_ordered), one(r.quoted_lt_wk), rec.expand(net.n, len(RECORD_FEATURES)),
            one(ns[ns_names.index("exploded_requirement")]),
            torch.tensor(float(g[g_names.index("freight_index")]), dtype=DTYPE),
            torch.tensor(float(g[g_names.index("fuel_index")]), dtype=DTYPE), ctx).numpy()[bought.index(r.sku)]
        lead_before_expedite = float(r.lead_time_wk) + float(r.weeks_saved)
        rows.append((k, r.sku, r.po_id, *feats, lead_before_expedite - float(r.quoted_lt_wk),
                     float(r.fill_ratio), float(r.quoted_lt_wk), float(r.qty_ordered)))
    return pd.DataFrame(rows, columns=["week", "sku", "po_id", *LEADTIME_FEATURES, "delay", "fill",
                                       "quote", "qty_ordered"])


def _with_splits(t: OperatorTables, splits: SplitConfig) -> OperatorTables:
    def tag(df: pd.DataFrame) -> pd.DataFrame:
        return df.assign(split=[splits.split_of(int(w)) for w in df["week"]])
    return OperatorTables(tag(t.allocation), tag(t.production), tag(t.yield_), tag(t.lead_time))


def stack_tables(per_dataset: dict[str, OperatorTables]) -> OperatorTables:
    """Concatenate several datasets' tables, keeping a `dataset` column."""
    def cat(attr: str) -> pd.DataFrame:
        return pd.concat([getattr(t, attr).assign(dataset=name) for name, t in per_dataset.items()],
                         ignore_index=True)
    return OperatorTables(cat("allocation"), cat("production"), cat("yield_"), cat("lead_time"))


def feature_matrix(df: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    return df[list(names)].to_numpy(dtype=np.float64)
