"""Operator inputs from quantities the weekly step has in hand. [DOC §4.4, Appendix B]

The same functions serve training (from history, see history.py) and rollouts
(Phase 6, from the world model's own state), so an operator never sees a feature
it could not have at that point of the week:

  allocation   plan (action), availability = on hand + this week's arrivals, capacity
  production   the allocation just made, capacity, stoppage share
  yield        the units just started, line load
  lead time    the order (action), the supplier's quote at placement, the supplier's
               delivery record at the close of the previous week (known.RECORD_FEATURES:
               on-time share, fill rate, weeks late over 4 and 13 weeks - never the
               generator's hidden OTIF / availability, Phase 6E), the SKU's weekly
               requirement, freight / fuel
  capacity     what last week's plan expected (known.known_capacity_table): an unplanned
               breakdown is not known in its first week

Every function returns a [rows, F] tensor whose columns are named in *_FEATURES.
Scale-free by design: quantities enter as log1p or as ratios.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hgwm.operators.known import RECORD_FEATURES
from hgwm.transition.bookkeeping import TOL, explode_bom, feasible_production
from hgwm.transition.network import WMNetwork

CAP = 5.0          # ratios (cover, capacity headroom) are clipped to [0, CAP]

ALLOCATION_FEATURES = ("log_plan", "proportional_share", "material_cover", "demand_share",
                       "capacity_cover", "is_finished", "log_unit_cost")
PRODUCTION_FEATURES = ("log_alloc", "alloc_over_plan", "line_load", "outage_share", "is_finished",
                       "log_unit_cost")
YIELD_FEATURES = ("log_started", "line_load", "is_finished", "log_unit_cost")
LEADTIME_FEATURES = ("log_qty", "weeks_ordered", "quote_wk", *RECORD_FEATURES, "freight_index",
                     "fuel_index", "log_unit_cost")

# Phase 6E test E - operators as specified: z + action + exogenous only (plus the same week's
# upstream output along the allocate -> produce -> yield chain). Stock, the proportional share
# and the supplier record are state: they reach the heads only through z. The proportional
# rule stays fixed arithmetic in the allocation output (AllocationHead), not an input.
FEATURE_SETS = ("full", "spec")
SPEC_INPUTS = {
    "allocation": ("log_plan", "capacity_cover"),
    "production": ("log_alloc", "alloc_over_plan", "line_load", "outage_share"),
    "yield": ("log_started", "line_load"),
    "lead_time": ("log_qty", "weeks_ordered", "quote_wk", "freight_index", "fuel_index"),
}
_FULL = {"allocation": ALLOCATION_FEATURES, "production": PRODUCTION_FEATURES, "yield": YIELD_FEATURES,
         "lead_time": LEADTIME_FEATURES}


def head_columns(feature_set: str, head: str) -> tuple[int, ...]:
    """Positions, in the full feature vector of `head`, of the columns its MLP reads."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}; use one of {FEATURE_SETS}")
    full = _FULL[head]
    names = full if feature_set == "full" else SPEC_INPUTS[head]
    return tuple(full.index(n) for n in names)


@dataclass(frozen=True)
class OperatorContext:
    """Static per-node values the operators need, aligned with WMNetwork order."""
    net: WMNetwork
    log_unit_cost: torch.Tensor          # [N]
    made: torch.Tensor                   # [M] long: rows of allocation / production / yield
    bought: torch.Tensor                 # [K] long: rows of lead time

    @staticmethod
    def build(net: WMNetwork, unit_cost: dict[str, float]) -> "OperatorContext":
        cost = torch.tensor([float(unit_cost[s]) for s in net.skus], dtype=net.qty_per.dtype)
        return OperatorContext(net=net, log_unit_cost=torch.log1p(cost),
                               made=torch.nonzero(net.is_make).flatten(),
                               bought=torch.nonzero(~net.is_make).flatten())


def _ratio(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    return torch.where(den > TOL, num / den.clamp_min(TOL), torch.full_like(num, CAP)).clamp(0.0, CAP)


def _static(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """A per-node constant broadcast to the batch shape of `like`."""
    return values.to(like.dtype).expand(like.shape)


def _line_values(values_r: torch.Tensor, net: WMNetwork) -> torch.Tensor:
    """Per-line values [..., R] spread to the products made on each line [..., N]."""
    return values_r @ net.line_of.to(values_r.dtype).T


def allocation_features(plan: torch.Tensor, available: torch.Tensor, capacity: torch.Tensor,
                        ctx: OperatorContext) -> torch.Tensor:
    net = ctx.net
    req = explode_bom(plan, net)                                         # per component
    cover_c = _ratio(available, req)                                     # [N] per component
    uses = (net.qty_per > 0).T                                           # [product, component]
    cover_p = torch.where(uses, cover_c.unsqueeze(-2), torch.full_like(cover_c, CAP).unsqueeze(-2)).min(-1).values
    scarcest = torch.where(uses, cover_c.unsqueeze(-2), torch.full_like(cover_c, 1e9).unsqueeze(-2)).argmin(-1)
    q_t = net.qty_per.to(plan.dtype).T.expand(*plan.shape[:-1], net.n, net.n)    # [..., product, component]
    own = plan * q_t.gather(-1, scarcest.unsqueeze(-1)).squeeze(-1)
    share = _ratio(own, req.gather(-1, scarcest)).clamp(0, 1)
    load = plan @ net.line_of.to(plan.dtype)
    prop = _ratio(feasible_production(plan, available, capacity, net), plan).clamp(0, 1)
    cols = [torch.log1p(plan), prop, cover_p, share, _line_values(_ratio(capacity, load), net).expand(plan.shape),
            _static(net.is_finished, plan), _static(ctx.log_unit_cost, plan)]
    return torch.stack(cols, dim=-1)[..., ctx.made, :]


def production_features(alloc: torch.Tensor, plan: torch.Tensor, capacity: torch.Tensor,
                        outage_share: torch.Tensor, ctx: OperatorContext) -> torch.Tensor:
    net = ctx.net
    load = _ratio(alloc @ net.line_of.to(alloc.dtype), capacity)
    cols = [torch.log1p(alloc), _ratio(alloc, plan).clamp(0, 1), _line_values(load, net),
            _line_values(outage_share.to(alloc.dtype), net).expand(alloc.shape), _static(net.is_finished, alloc),
            _static(ctx.log_unit_cost, alloc)]
    return torch.stack(cols, dim=-1)[..., ctx.made, :]


def yield_features(started: torch.Tensor, capacity: torch.Tensor, ctx: OperatorContext) -> torch.Tensor:
    net = ctx.net
    load = _ratio(started @ net.line_of.to(started.dtype), capacity)
    cols = [torch.log1p(started), _line_values(load, net), _static(net.is_finished, started),
            _static(ctx.log_unit_cost, started)]
    return torch.stack(cols, dim=-1)[..., ctx.made, :]


def leadtime_features(ordered: torch.Tensor, quote: torch.Tensor, record: torch.Tensor,
                      weekly_requirement: torch.Tensor, freight: torch.Tensor,
                      fuel: torch.Tensor, ctx: OperatorContext) -> torch.Tensor:
    """Per bought SKU ([..., N] inputs; `record` [..., N, 6] = the supplier's delivery record,
    already mapped to the SKU it supplies)."""
    shape = ordered.shape
    if record.shape[-1] != len(RECORD_FEATURES):
        raise ValueError(f"record needs {len(RECORD_FEATURES)} columns, got {record.shape[-1]}")
    cols = [torch.log1p(ordered), _ratio(ordered, weekly_requirement), quote,
            *record.to(ordered.dtype).expand(*shape, len(RECORD_FEATURES)).unbind(-1),
            freight.expand(shape), fuel.expand(shape), ctx.log_unit_cost.to(ordered.dtype).expand(shape)]
    return torch.stack([c.to(ordered.dtype) for c in cols], dim=-1)[..., ctx.bought, :]
