"""What turns a week's actions into its outcomes: three interchangeable operator sets.

  ModelOperators   the trained encoder + MLP heads (Phase 5R): encode the re-built state,
                   then allocation -> production (learned), yield constant per SKU (D6),
                   lead time sampled from the delay probabilities (D5), fill learned
  RuleOperators    the fixed-rule baseline: proportional allocation, full throughput,
                   constant yield, lead time = quote, full delivery
  OracleOperators  the actual outcomes from history (tests: a rollout must equal history)

All return `Outcomes`, which the step feeds to the exact bookkeeping. Made components
complete after their planned lead time (a make flow-time operator is Phase 13).
Model and rule operators expect batched states [B, ...].
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from hgwm.encoder.dataset import stack_graphs
from hgwm.encoder.normalize import FeatureScaler
from hgwm.encoder.rebuild import RebuildContext, rebuild_features, scale_features
from hgwm.graph.schema import NS, RES, SUP
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.apply import run_lead_time, run_production_chain
from hgwm.operators.features import OperatorContext
from hgwm.operators.heads import DELAY_CLASSES, delay_mode, sample_delay
from hgwm.operators.known import RECORD_FEATURES, supplier_record_book
from hgwm.operators.lateness import Lateness, shift_late
from hgwm.operators.model import OperatorModel
from hgwm.transition.inputs import WeekActions, WeekExogenous
from hgwm.transition.replay import HistoryReplay
from hgwm.transition.rollout_state import RolloutState

DTYPE = torch.float64
FIRST_LATE = DELAY_CLASSES.index(1)


@dataclass(frozen=True)
class Outcomes:
    started: Tensor             # [..., N] units started
    yield_frac: Tensor          # [..., N] good / started used by the bookkeeping
    yield_feature: Tensor       # [..., N] the week's yield as the encoder will read it
    wip_lead: Tensor            # [..., N] weeks until a made-component lot completes
    fill: Tensor                # [..., N] share of this week's orders that will arrive
    order_lead: Tensor          # [..., N] weeks until this week's orders arrive (before expedites)
    whole_units: bool = False
    line_memory: Tensor | None = None       # lateness state after the week (rollout_state)
    supplier_patch: Tensor | None = None


class WeekOperators(Protocol):
    def __call__(self, state: RolloutState, actions: WeekActions, exo: WeekExogenous,
                 available: Tensor) -> Outcomes: ...


# --------------------------------------------------------------------------- week values

@dataclass(frozen=True)
class WeekValues:
    """The operator inputs that come from the week's exogenous rows. Phase 6E: the operators
    see `known_capacity` / `known_outage` (last week's plan); `capacity` is the physical limit
    the projection enforces. The supplier's hidden OTIF / availability are not read."""
    capacity: Tensor        # [R] available incl. overtime, after outages (physical)
    known_capacity: Tensor  # [R] what last week's plan expected
    known_outage: Tensor    # [R] stoppage share last week's plan expected
    quote: Tensor           # [N] supplier quote for bought SKUs (0 elsewhere)
    requirement: Tensor     # [N] exploded weekly requirement
    freight: Tensor         # []
    fuel: Tensor            # []

    @staticmethod
    def of(exo: WeekExogenous, rc: RebuildContext) -> "WeekValues":
        res, sup = exo.node_rows[RES].to(DTYPE), exo.node_rows[SUP].to(DTYPE)
        per_sku = lambda name: rc.supplier_matrix @ sup[:, rc.col(SUP, name)]      # noqa: E731
        g = exo.global_row.to(DTYPE)
        cap = res[:, rc.col(RES, "available_capacity")]
        known = exo.known_capacity.to(DTYPE) if exo.known_capacity is not None else cap
        outage = (exo.known_outage.to(DTYPE) if exo.known_outage is not None
                  else res[:, rc.col(RES, "outage_share")])
        return WeekValues(cap, known, outage, per_sku("quoted_lt_wk"),
                          rc.requirement(exo.node_rows[NS].to(DTYPE)),
                          g[rc.global_names.index("freight_index")], g[rc.global_names.index("fuel_index")])


def operator_context(rc: RebuildContext) -> OperatorContext:
    net = rc.net
    return OperatorContext(net=net, log_unit_cost=torch.log1p(rc.unit_cost),
                           made=torch.nonzero(net.is_make).flatten(), bought=torch.nonzero(~net.is_make).flatten())


def _b(v: Tensor, batch: tuple[int, ...]) -> Tensor:
    return v.to(DTYPE).expand(*batch, *v.shape)


def _bn(v: Tensor, batch: tuple[int, ...], dims: int) -> Tensor:
    """Expand a value whose own shape has `dims` dims, given unbatched or already per path."""
    return v.to(DTYPE).expand(*batch, *v.shape[v.dim() - dims:])


def rule_allocation(actions: WeekActions, default):
    """E1: a policy's fixed allocation rule (actions.granted) replaces the allocation operator."""
    if actions.granted is None:
        return default
    granted = actions.granted
    return lambda f: granted.to(f.dtype).expand(f.shape[:-1])


class _Fixed:
    """Shared by the rule and model operators."""

    def __init__(self, rc: RebuildContext, constant_yield: Tensor, horizon: int = 16):
        self.rc, self.ctx, self.horizon = rc, operator_context(rc), horizon
        net = rc.net
        self.constant_yield = torch.where(net.is_make, constant_yield.to(DTYPE), torch.ones(net.n, dtype=DTYPE))
        self.wip_lead = rc.lead_eff.clamp(1, horizon)
        self.lateness, self.copy = None, 0

    def with_lateness(self, lateness: Lateness, copy: int):
        """Late lots and linked supplier delays; the start state must be prepared (lateness_start)."""
        self.lateness, self.copy = lateness, copy
        return self

    def _lots(self, out: Outcomes, state: RolloutState, capacity: Tensor, generator) -> Outcomes:
        """Lots started this week that finish late, and the lines' memory after the week."""
        lots = self.lateness.lots if self.lateness is not None else None
        if lots is None:
            return replace(out, line_memory=state.line_memory)
        if state.line_memory is None:
            raise ValueError("late lots need the lines' memory in the start state (lateness_start)")
        line_of = self.rc.net.line_of.to(DTYPE)                                       # [N, R]
        busy = lots.busy((out.started @ line_of) / capacity.clamp_min(1.0))
        p = lots.probability(busy, state.line_memory, self.copy) @ line_of.T
        late = torch.rand(p.shape, generator=generator, dtype=DTYPE) < p
        lead = out.wip_lead + lots.extra_weeks * (late & self.rc.net.is_component_make).to(DTYPE)
        return replace(out, wip_lead=lead.clamp(max=self.horizon), line_memory=lots.advance(state.line_memory, busy))

    def _delay(self, probs: Tensor, z: Tensor | None, generator) -> Tensor:
        """Sampled delay class of this week's orders [..., n_bought]; `z` per supplier [..., n_sup]."""
        if self.lateness is not None:
            probs = shift_late(probs, self.lateness.late_shift, FIRST_LATE)
        if z is None:
            return sample_delay(probs, generator)
        sup = self.rc.supplier_matrix[self.ctx.bought].argmax(-1)
        return sample_delay(probs, u=self.lateness.patches.uniform(z[..., sup], generator).to(probs.dtype))

    def _patch(self, state: RolloutState, generator) -> Tensor | None:
        if self.lateness is None or self.lateness.patches is None:
            return state.supplier_patch
        if state.supplier_patch is None:
            raise ValueError("linked delays need the suppliers' patches in the start state (lateness_start)")
        return self.lateness.patches.advance(state.supplier_patch, generator)

    def _finish(self, batch, chain, lead_time, fill) -> Outcomes:
        net = self.rc.net
        y = torch.ones(*batch, net.n, dtype=DTYPE).index_copy(-1, self.ctx.made, chain.yield_frac.to(DTYPE))
        return Outcomes(started=chain.started.to(DTYPE), yield_frac=y, yield_feature=_b(self.constant_yield, batch),
                        wip_lead=_b(self.wip_lead, batch), fill=fill.to(DTYPE),
                        order_lead=lead_time.clamp(1, self.horizon).to(DTYPE))

    def _const_yield_fn(self):
        rows = self.constant_yield[self.ctx.made]
        return lambda f: rows.to(f.dtype).expand(f.shape[:-1])


class RuleOperators(_Fixed):
    def __call__(self, state, actions, exo, available) -> Outcomes:
        b, v = state.batch, WeekValues.of(exo, self.rc)
        chain = run_production_chain(_bn(actions.plan, b, 1), available, _b(v.capacity, b), _b(v.known_outage, b),
                                     self.ctx, allocation_fn=rule_allocation(actions, None),
                                     yield_fn=self._const_yield_fn(),
                                     feature_capacity=_b(v.known_capacity, b))
        lead = torch.where(self.rc.net.is_make, torch.ones(self.rc.net.n, dtype=DTYPE), v.quote.round().clamp_min(1))
        return self._finish(b, chain, _b(lead, b), torch.ones(*b, self.rc.net.n, dtype=DTYPE))


class ModelOperators(_Fixed):
    """One trained ensemble member. `sample=False` uses the most likely delay.
    `learned_yield=True` (6F.8) uses the yield head instead of the constant yield (D6)."""

    def __init__(self, model: OperatorModel, scaler: FeatureScaler | None, rc: RebuildContext, constant_yield: Tensor,
                 edge_index, generator: torch.Generator | None = None, sample: bool = True, horizon: int = 16,
                 learned_yield: bool = False):
        super().__init__(rc, constant_yield, horizon)
        self.model, self.scaler, self.edge_index = model.eval(), scaler, edge_index
        self.generator, self.sample, self.learned_yield = generator, sample, learned_yield

    def encode(self, state: RolloutState) -> Tensor:
        """z for every SKU node: [B, N, latent]."""
        b = state.batch
        if self.model.encoder is None:
            return torch.zeros(*b, self.rc.net.n, self.model.heads.latent_dim)
        raw, g = rebuild_features(self.rc, state)
        extra = self.scaler.columns[SUP][len(self.rc.feature_names[SUP]):]
        if extra:                                    # test E: supplier record on the supplier nodes
            if tuple(extra) != RECORD_FEATURES:
                raise ValueError(f"unexpected extra supplier columns {extra}")
            rec = supplier_record_book(state.book, state.week, self.rc.supplier_matrix, self.rc.po_rows)
            raw = {**raw, SUP: torch.cat([raw[SUP], rec.to(raw[SUP].dtype)], dim=-1)}
        rows, g = scale_features(self.scaler, raw, g)
        x, edges, gx, batch = stack_graphs(rows, g, self.edge_index)
        bsz = int(torch.tensor(b).prod()) if b else 1
        z = self.model.latent(self.model.encoder(x, edges, gx, batch), self.edge_index, bsz)
        return z.reshape(*b, self.rc.net.n, -1)

    def record(self, state: RolloutState) -> Tensor:
        """Each bought SKU's supplier delivery record at the close of the state's week [B, N, 6]."""
        rc = self.rc
        per_sup = supplier_record_book(state.book, state.week, rc.supplier_matrix, rc.po_rows)
        return torch.einsum("...sk,ns->...nk", per_sup, rc.supplier_matrix.to(per_sup.dtype))

    @torch.no_grad()
    def __call__(self, state, actions, exo, available) -> Outcomes:
        b, v, heads = state.batch, WeekValues.of(exo, self.rc), self.model.heads
        z = self.encode(state)
        z_made, z_bought = z[..., self.ctx.made, :], z[..., self.ctx.bought, :]
        yield_fn = heads.bind("yield_", z_made) if self.learned_yield else self._const_yield_fn()
        chain = run_production_chain(_bn(actions.plan, b, 1), available, _b(v.capacity, b), _b(v.known_outage, b),
                                     self.ctx, rule_allocation(actions, heads.bind("allocation", z_made)),
                                     heads.bind("production", z_made),
                                     yield_fn, feature_capacity=_b(v.known_capacity, b))

        patch = self._patch(state, self.generator) if self.sample else None

        def delay_fn(f):
            probs = heads.lead_time(z_bought, f)[0]
            return self._delay(probs, patch, self.generator) if self.sample else delay_mode(probs)
        out = run_lead_time(_bn(actions.ordered, b, 1), _b(v.quote, b), self.record(state),
                            _b(v.requirement, b), _b(v.freight, b).unsqueeze(-1), _b(v.fuel, b).unsqueeze(-1),
                            self.ctx, delay_fn, lambda f: heads.lead_time(z_bought, f)[1])
        done = replace(self._finish(b, chain, out.lead_time, out.fill), supplier_patch=patch)
        done = self._lots(done, state, v.capacity, self.generator) if self.sample else done
        return replace(done, yield_feature=done.yield_frac) if self.learned_yield else done


class OracleOperators:
    """The recorded outcomes of each week (history replay inputs)."""

    def __init__(self, replay: HistoryReplay, tensors: GraphTensors):
        self.replay, self.tensors = replay, tensors
        self._yield_col = list(tensors.feature_names[NS]).index("yield")

    def __call__(self, state, actions, exo, available) -> Outcomes:
        x = self.replay.inputs(exo.week)
        b = state.batch
        y = torch.from_numpy(np.asarray(self.tensors.x[NS][self.tensors.week_position(exo.week), :, self._yield_col],
                                        dtype=np.float64))
        return Outcomes(started=_b(x.started, b), yield_frac=_b(x.yield_frac, b), yield_feature=_b(y, b),
                        wip_lead=_b(x.wip_lead, b), fill=_b(x.fill_ratio, b), order_lead=_b(x.order_lead, b),
                        whole_units=True)
