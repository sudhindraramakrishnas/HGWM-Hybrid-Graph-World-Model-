"""Phase 6F.8: the world model's inputs rebuilt from a rollout state (one graph row per path).

Each simulated week the world model (hgwm.encoder.world) reads, for state week w and plan week
k = w+1, exactly what it read in training:

  state rows     the Phase 6 base columns (hgwm.encoder.rebuild, exact) + the 6F snapshot columns
                 rebuilt from the rollout state:
                   backlog_due / backlog_deferred   from the backlog lots (due next week vs lumps)
                   overdue_po_qty / next_promise_wk from the open purchase orders in the order book
                 + the plan columns, which are decisions, not state, so they come from the plans
                   in force (history: the plan of record published at the close of w):
                   por_* (next 4 weeks), priority_boost, weeks_to_qend, ss_boost_left, line plans
                 History inputs (hist_*, sum_*, the supplier delivery record) are 0 after scaling:
                 the default world model is the snapshot model (6F.4b decision).
  conditions     week k's plan and orders (the policy's actions), forecast, known capacity /
                 outage, supplier quotes and the graph-level series (the week's exogenous values)
  physics        the fixed rationing arithmetic (allocation_features on week k's plan, the stock
                 available in the week and the known capacity), 0 where nothing is planned

On actual history the rebuilt rows equal the training inputs (tests/transition/test_world_rollout.py).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from hgwm.data.feature_roles import GLOBAL
from hgwm.data.loader import PilotDataset
from hgwm.encoder.dataset import GraphBank
from hgwm.encoder.history_summary import compact_history
from hgwm.encoder.normalize import FeatureScaler
from hgwm.encoder.outlook_state import history_columns
from hgwm.encoder.rebuild import RebuildContext, rebuild_features
from hgwm.encoder.rich_state import NO_PROMISE, NS_POR, RES_PLAN
from hgwm.encoder.world import PHYSICS, PHYSICS_CAP, edge_weights
from hgwm.graph.schema import NS, RES, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.conditions import COND_COLUMNS, ConditionScaler
from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    OperatorContext,
    allocation_features,
)
from hgwm.operators.known import RECORD_FEATURES
from hgwm.transition.inputs import WeekActions, WeekExogenous
from hgwm.transition.rollout_state import DTYPE, RolloutState

PLAN_COLUMNS = {NS: NS_POR + ("priority_boost", "weeks_to_qend", "ss_boost_left"), RES: RES_PLAN}
STATE_COLUMNS = {NS: ("backlog_due", "backlog_deferred", "overdue_po_qty", "next_promise_wk")}
_PHYS = [ALLOCATION_FEATURES.index(c) for c in PHYSICS]


@dataclass(frozen=True)
class WorldInputs:
    rc: RebuildContext
    ctx: OperatorContext
    columns: Mapping[str, tuple[str, ...]]      # the model's input columns per node type (scaler order)
    scaler: FeatureScaler
    cond_scaler: ConditionScaler
    plan_rows: Mapping[str, np.ndarray]         # node type -> [T, n, F] raw history rows (plan columns)
    weeks: np.ndarray                           # [T] state weeks of plan_rows
    zeroed: Mapping[str, list[int]]             # history inputs set to 0 after scaling
    edge_index: Mapping[tuple[str, str, str], Tensor]
    edge_weight: Mapping[tuple[str, str, str], Tensor]

    @staticmethod
    def build(rc: RebuildContext, ctx: OperatorContext, ds: PilotDataset, tensors: GraphTensors,
              schema: NetworkSchema, scaler: FeatureScaler, cond_scaler: ConditionScaler) -> WorldInputs:
        rich = compact_history(tensors, ds, schema)
        columns = {t: tuple(c) for t, c in rich.feature_names.items()}
        for t, cols in columns.items():
            if tuple(scaler.columns[t]) != cols:
                raise ValueError(f"{t}: the scaler's columns differ from the compact world inputs")
            base = rc.feature_names[t]
            if cols[:len(base)] != tuple(base):
                raise ValueError(f"{t}: world inputs do not start with the base columns")
        return WorldInputs(
            rc=rc, ctx=ctx, columns=columns, scaler=scaler, cond_scaler=cond_scaler,
            plan_rows={t: np.asarray(rich.x[t], dtype=np.float64) for t in PLAN_COLUMNS},
            weeks=np.asarray(rich.weeks),
            zeroed=history_columns(columns, extra={SUP: tuple(RECORD_FEATURES)}),
            edge_index={k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in tensors.edge_index.items()},
            edge_weight=edge_weights(dict(tensors.edge_attr)))

    # ------------------------------------------------------------------ state rows
    def raw_rows(self, state: RolloutState) -> tuple[dict[str, Tensor], Tensor]:
        """Raw (unscaled) rows [..., n_t, F] in the model's column order; history inputs left at 0."""
        base, g = rebuild_features(self.rc, state)
        pos = np.flatnonzero(self.weeks == state.week)
        if pos.size == 0:
            raise KeyError(f"no plans in force for state week {state.week}")
        out = {}
        for t, cols in self.columns.items():
            rows = torch.zeros(*state.batch, base[t].shape[-2], len(cols), dtype=DTYPE)
            rows[..., :base[t].shape[-1]] = base[t]
            for c in PLAN_COLUMNS.get(t, ()):
                j = cols.index(c)
                rows[..., j] = torch.from_numpy(self.plan_rows[t][pos[0], :, j])
            out[t] = rows
        for c, v in self._state_columns(state).items():
            out[NS][..., self.columns[NS].index(c)] = v
        for t, cols in state.overrides.items():         # E1: the planner's own plans, per path
            for c, v in cols.items():
                out[t][..., self.columns[t].index(c)] = v
        return out, g

    def _state_columns(self, state: RolloutState) -> dict[str, Tensor]:
        net, w, book = self.rc.net, state.week, state.book
        bl = state.wm.backlog
        spread = lambda v: torch.zeros_like(state.wm.on_hand).index_copy(-1, net.finished_index, v)
        open_po = book.open_at(w) & self.rc.po_rows.unsqueeze(-1)
        overdue = torch.where(open_po & (book.promised <= w), book.qty, torch.zeros_like(book.qty)).sum(-1)
        ahead = torch.where(open_po & (book.promised > w), (book.promised - w).clamp(max=NO_PROMISE),
                            torch.full_like(book.promised, float(NO_PROMISE)))
        nxt = ahead.min(-1).values if ahead.shape[-1] else torch.full_like(overdue, float(NO_PROMISE))
        return {"backlog_due": spread(bl.due_next_week()), "backlog_deferred": spread(bl.deferred()),
                "overdue_po_qty": overdue, "next_promise_wk": nxt}

    def scaled_rows(self, state: RolloutState) -> tuple[dict[str, Tensor], Tensor]:
        raw, g = self.raw_rows(state)
        x = {}
        for t, v in raw.items():
            s = self.scaler.transform_torch(t, v)
            if self.zeroed.get(t):
                s[..., self.zeroed[t]] = 0.0
            x[t] = s
        return x, self.scaler.transform_torch(GLOBAL, g)

    # ------------------------------------------------------------------ week-k conditions + physics
    def raw_conditions(self, actions: WeekActions, exo: WeekExogenous) -> tuple[dict[str, Tensor], Tensor]:
        """Week k's conditions [n_t, C] (raw units, COND_COLUMNS order) and graph-level row [G]."""
        rc, net = self.rc, self.rc.net
        ns, sup = exo.node_rows[NS].to(DTYPE), exo.node_rows[SUP].to(DTYPE)
        forecast = torch.where(net.is_finished, ns[:, rc.col(NS, "forecast")], torch.zeros(net.n, dtype=DTYPE))
        plan = torch.where(net.is_make, actions.plan.to(DTYPE), torch.zeros(net.n, dtype=DTYPE))
        cap = (exo.known_capacity if exo.known_capacity is not None
               else exo.node_rows[RES][:, rc.col(RES, "available_capacity")]).to(DTYPE)
        outage = (exo.known_outage if exo.known_outage is not None
                  else exo.node_rows[RES][:, rc.col(RES, "outage_share")]).to(DTYPE)
        ordered = actions.ordered.to(DTYPE)
        shape = torch.broadcast_shapes(plan.shape, ordered.shape)       # [N] or [B, N] (per path, E1)
        cond = {NS: torch.stack([plan.expand(shape), ordered.expand(shape), forecast.expand(shape)], dim=-1),
                RES: torch.stack([cap, outage], dim=-1),
                SUP: sup[:, rc.col(SUP, "quoted_lt_wk")].unsqueeze(-1)}
        return cond, exo.global_row.to(DTYPE)

    def physics(self, plan: Tensor, available: Tensor, known_capacity: Tensor) -> Tensor:
        """[..., N, 4] fixed rationing arithmetic for made items with a plan (0 elsewhere)."""
        made = self.ctx.made
        plan = plan.to(DTYPE).expand(available.shape)
        feats = allocation_features(plan, available, known_capacity.to(DTYPE).expand(*available.shape[:-1], -1),
                                    self.ctx)[..., _PHYS]                                   # [..., M, 4]
        feats = torch.where(plan[..., made].unsqueeze(-1) > 0, feats.clamp(0.0, PHYSICS_CAP), torch.zeros_like(feats))
        out = torch.zeros(*available.shape, len(PHYSICS), dtype=DTYPE)
        out[..., made, :] = feats
        return out

    def bank(self, state: RolloutState, actions: WeekActions, exo: WeekExogenous, available: Tensor) -> GraphBank:
        """One graph row per rollout path (state.batch flattened), ready for WorldOperatorModel.encode."""
        x, g = self.scaled_rows(state)
        b = int(np.prod(state.batch)) if state.batch else 1
        cond, cg = self.raw_conditions(actions, exo)
        cond_scaled = {t: torch.from_numpy(self.cond_scaler.cond(t, v.numpy())).expand(b, *v.shape[-2:])
                       for t, v in cond.items() if t in COND_COLUMNS}
        cap = cond[RES][:, 0]
        phys = self.physics(actions.plan, available, cap).reshape(b, self.rc.net.n, len(PHYSICS))
        cg_scaled = self.scaler.transform_torch(GLOBAL, cg).expand(b, -1)
        return GraphBank(
            names=("rollout",), weeks=np.arange(b),
            x={t: v.reshape(b, *v.shape[-2:]) for t, v in x.items()}, global_x=g.reshape(b, -1),
            edge_index=dict(self.edge_index), edge_weight=dict(self.edge_weight),
            cond=cond_scaled, cond_global=cg_scaled, phys=phys.to(torch.float32))
