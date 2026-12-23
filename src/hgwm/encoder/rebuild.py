"""Re-encoding: rebuild every encoder input from a rollout state (Phase 6, task 6.2).

The encoder reads the state at the close of a week as node feature rows (graph tensors).
In history those rows come from the ETL; in a rollout they must come from the world
model's own state. Following the Phase 3 rebuild tags:

  static / scenario / policy   taken from the week's observed rows (`state.observed`)
  state                        on hand, backlog, pipeline buckets (planner view), open POs
  rollout                      yield, exploded requirement, demand exposure, cover,
                               capacity used / utilization / remaining, trailing supplier
                               stats, distance to the nearest binding line

On actual history the rebuilt rows equal the ETL's graph tensors (tested), so the same
encoder reads history and rollouts identically.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from hgwm.data.feature_roles import GLOBAL
from hgwm.data.loader import PilotDataset
from hgwm.encoder.normalize import FeatureScaler
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.features import explosion_table, hop_distances
from hgwm.graph.schema import DEM, NS, RES, SUP, SUPPLIES, NetworkSchema
from hgwm.graph.snapshots import GraphTensors
from hgwm.transition.network import WMNetwork
from hgwm.transition.rollout_state import RolloutState

DTYPE = torch.float64
TRAILING = ("lt_realised_trailing", "fill_rate_trailing", "otif_realised_trailing")


@dataclass(frozen=True)
class RebuildContext:
    net: WMNetwork
    feature_names: Mapping[str, tuple[str, ...]]
    global_names: tuple[str, ...]
    explosion: Tensor           # [F, N] units of each SKU per finished unit (finished: 1 of itself)
    unit_cost: Tensor           # [N]
    supplier_matrix: Tensor     # [N, n_sup] 1 where the SKU is bought from the supplier
    po_rows: Tensor             # [N] bool: bought SKUs (their book slots are purchase orders)
    dist_to_line: Mapping[str, Tensor]   # node type -> [n_t, R] hops to each line
    n_buckets: int
    binding_utilization: float
    no_binding_distance: float
    cover_cap: float
    trailing_window: int
    lead_eff: Tensor            # [N] planned replenishment lead time (made components incl. transfer)

    def col(self, node_type: str, name: str) -> int:
        return self.feature_names[node_type].index(name)

    @staticmethod
    def build(ds: PilotDataset, graph: StaticGraph, net: WMNetwork, tensors: GraphTensors,
              schema: NetworkSchema) -> "RebuildContext":
        if tuple(graph.key_of[n] for n in tensors.node_ids[NS]) != net.skus:
            raise ValueError("graph tensors' SKU order differs from the network's")
        if tuple(graph.key_of[n] for n in tensors.node_ids[RES]) != net.lines:
            raise ValueError("graph tensors' line order differs from the network's")
        expl = explosion_table(ds).loc[list(net.finished), list(net.skus)]
        cost = ds.table("mdm_skus").set_index("sku")["unit_cost"].astype(float)
        sup_ids = list(tensors.node_ids[SUP])
        sm = torch.zeros(net.n, len(sup_ids), dtype=DTYPE)
        for sup, sku, _ in graph.edge_pairs(SUPPLIES):
            sm[net.skus.index(graph.key_of[sku]), sup_ids.index(sup)] = 1.0
        if (sm.sum(1) > 1).any():
            raise ValueError("rollouts assume one supplier per bought SKU")
        hops = hop_distances(graph)
        res_ids = tensors.node_ids[RES]
        far = float(schema.features.no_binding_distance)
        dist = {t: torch.tensor([[float(hops[n].get(r, far)) for r in res_ids] for n in ids], dtype=DTYPE)
                for t, ids in tensors.node_ids.items()}
        skus = ds.table("mdm_skus").set_index("sku")
        lead = [float(skus.at[s, "lead_time_wk"]) + (schema.mfg_transfer_wk if bool(net.is_component_make[i]) else 0)
                for i, s in enumerate(net.skus)]
        f = schema.features
        return RebuildContext(
            net=net, feature_names={t: tuple(n) for t, n in tensors.feature_names.items()},
            global_names=tuple(tensors.global_feature_names),
            explosion=torch.tensor(expl.to_numpy(float), dtype=DTYPE),
            unit_cost=torch.tensor([float(cost[s]) for s in net.skus], dtype=DTYPE),
            supplier_matrix=sm, po_rows=~net.is_make, dist_to_line=dist,
            n_buckets=int(f.pipeline_buckets), binding_utilization=float(f.binding_utilization),
            no_binding_distance=far, cover_cap=float(f.cover_cap_weeks),
            trailing_window=int(f.trailing_window_weeks), lead_eff=torch.tensor(lead, dtype=DTYPE))

    # ------------------------------------------------------------------ scenario-derived values
    def requirement(self, ns_rows: Tensor) -> Tensor:
        """Exploded requirement [..., N] from the finished SKUs' forecast in ns rows [..., N, F]."""
        fc = ns_rows[..., self.net.finished_index, self.col(NS, "forecast")]
        return fc @ self.explosion

    def exposure(self, ns_rows: Tensor) -> Tensor:
        dm = ns_rows[..., self.net.finished_index, self.col(NS, "demand_actual")]
        cost = self.unit_cost[self.net.finished_index]
        return (dm * cost) @ (self.explosion > 0).to(DTYPE)


def rebuild_features(ctx: RebuildContext, state: RolloutState) -> tuple[dict[str, Tensor], Tensor]:
    """Raw (unscaled) node feature rows [..., n_t, F] per type and global row [..., G]."""
    batch = state.batch
    rows = {t: v.to(DTYPE).expand(*batch, *v.shape).clone() for t, v in state.observed.node_rows.items()}
    g = state.observed.global_row.to(DTYPE).expand(*batch, *state.observed.global_row.shape).clone()
    net, w = ctx.net, state.week

    ns = rows[NS]
    ns[..., ctx.col(NS, "on_hand")] = state.wm.on_hand
    backlog = torch.zeros_like(state.wm.on_hand).index_copy(-1, net.finished_index, state.wm.backlog.total())
    ns[..., ctx.col(NS, "backlog")] = backlog
    buckets = state.book.planner_buckets(w, ctx.n_buckets)
    for k in range(ctx.n_buckets):
        ns[..., ctx.col(NS, f"pipe_k{k + 1}")] = buckets[..., k]
    open_qty = buckets.sum(-1)
    ns[..., ctx.col(NS, "pipeline_open_qty")] = open_qty
    ns[..., ctx.col(NS, "yield")] = state.yield_week
    req = ctx.requirement(ns)
    ns[..., ctx.col(NS, "exploded_requirement")] = req
    ns[..., ctx.col(NS, "demand_exposure_value")] = ctx.exposure(ns)
    cover = torch.where(req > 1e-9, (state.wm.on_hand + open_qty) / req.clamp_min(1e-9),
                        torch.full_like(req, ctx.cover_cap))
    ns[..., ctx.col(NS, "cover_weeks")] = cover.clamp(max=ctx.cover_cap)

    res = rows[RES]
    avail = res[..., ctx.col(RES, "available_capacity")]
    res[..., ctx.col(RES, "used")] = state.used
    util = torch.where(avail > 0, state.used / avail.clamp_min(1e-9), torch.ones_like(avail))
    res[..., ctx.col(RES, "utilization")] = util
    res[..., ctx.col(RES, "remaining_capacity")] = avail - state.used

    sup = rows[SUP]
    po_open = state.book.planner_buckets(w, ctx.n_buckets, rows=ctx.po_rows).sum(-1)
    sup[..., ctx.col(SUP, "open_po_qty")] = po_open @ ctx.supplier_matrix
    for j, name in enumerate(TRAILING):
        sup[..., ctx.col(SUP, name)] = state.trailing[..., j]

    binding = util >= ctx.binding_utilization                                    # [..., R]
    for t in (NS, RES, SUP, DEM):
        d = ctx.dist_to_line[t]                                                   # [n_t, R]
        hops = torch.where(binding.unsqueeze(-2), d, torch.full_like(d, float("inf"))).min(-1).values
        rows[t][..., ctx.col(t, "dist_to_binding")] = hops.clamp(max=ctx.no_binding_distance)
    for t, cols in getattr(state, "overrides", {}).items():        # E1: the planner's values
        names = ctx.feature_names[t]
        for c, v in cols.items():
            if c in names:
                rows[t][..., names.index(c)] = v
    return rows, g


def scale_features(scaler: FeatureScaler, rows: Mapping[str, Tensor], global_row: Tensor
                   ) -> tuple[dict[str, Tensor], Tensor]:
    return ({t: scaler.transform_torch(t, v) for t, v in rows.items()},
            scaler.transform_torch(GLOBAL, global_row))
