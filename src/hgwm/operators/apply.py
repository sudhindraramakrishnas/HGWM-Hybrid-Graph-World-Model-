"""Run the learned operators in the Appendix B order, with the fixed limits enforced.

    allocation   proposal = g x plan            (g from the operator, or g = 1: proportional rule)
                 alloc    = project(proposal)   (fixed: capacity, then shared materials)
    production   started  = r x alloc           (r in [0, 1]  =>  started <= alloc = feasible)
    yield        good     = y x started         (y in [0, 1]  =>  good <= started)

Any operator may be None, meaning its fixed fallback: proportional allocation, full
throughput (r = 1), or a constant yield. The returned quantities feed WeekInputs.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from hgwm.operators.features import (
    OperatorContext,
    allocation_features,
    leadtime_features,
    production_features,
    yield_features,
)
from hgwm.transition.bookkeeping import project_allocation

Fn = Callable[[torch.Tensor], torch.Tensor]     # [..., rows, F] -> [..., rows]


@dataclass(frozen=True)
class ProductionChain:
    proposal: torch.Tensor      # [..., N] g x plan
    alloc: torch.Tensor         # feasible allocation (capacity + materials)
    started: torch.Tensor
    good: torch.Tensor
    granted: torch.Tensor       # [..., M] per made product
    throughput: torch.Tensor
    yield_frac: torch.Tensor


def _spread(values_rows: torch.Tensor, like: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Rows [..., M] back to all nodes [..., N] (zeros elsewhere)."""
    return torch.zeros_like(like).index_copy(-1, rows, values_rows.to(like.dtype))


def run_production_chain(plan: torch.Tensor, available: torch.Tensor, capacity: torch.Tensor,
                         outage_share: torch.Tensor, ctx: OperatorContext, allocation_fn: Fn | None = None,
                         throughput_fn: Fn | None = None, yield_fn: Fn | None = None,
                         constant_yield: float = 1.0, whole_units: bool = False,
                         feature_capacity: torch.Tensor | None = None) -> ProductionChain:
    """`capacity` is the physical limit (projection). The operators' features use
    `feature_capacity` when given (what a planner knew, Phase 6E DA2); `outage_share` is the
    stoppage share the features see."""
    rows, net = ctx.made, ctx.net
    feat_cap = capacity if feature_capacity is None else feature_capacity
    plan_rows = plan[..., rows]
    granted = (allocation_fn(allocation_features(plan, available, feat_cap, ctx)).clamp(0, 1)
               if allocation_fn is not None else torch.ones_like(plan_rows))
    proposal = _spread(granted * plan_rows, plan, rows)
    alloc = project_allocation(proposal, available, capacity, net, whole_units)

    r = (throughput_fn(production_features(alloc, plan, feat_cap, outage_share, ctx)).clamp(0, 1)
         if throughput_fn is not None else torch.ones_like(plan_rows))
    started_rows = r * alloc[..., rows]
    if whole_units:
        started_rows = torch.floor(started_rows + 1e-9)
    started = _spread(started_rows, plan, rows)

    y = (yield_fn(yield_features(started, feat_cap, ctx)).clamp(0, 1)
         if yield_fn is not None else torch.full_like(plan_rows, constant_yield))
    good_rows = y * started_rows
    if whole_units:
        good_rows = torch.floor(good_rows + 1e-9)
    return ProductionChain(proposal, alloc, started, _spread(good_rows, plan, rows), granted, r, y)


@dataclass(frozen=True)
class OrderOutcome:
    lead_time: torch.Tensor     # [..., N] whole weeks >= 1 for ordered SKUs (1 elsewhere)
    fill: torch.Tensor          # [..., N] share of the order that will be delivered


def run_lead_time(ordered: torch.Tensor, quote: torch.Tensor, record: torch.Tensor,
                  weekly_requirement: torch.Tensor, freight: torch.Tensor, fuel: torch.Tensor,
                  ctx: OperatorContext, delay_fn: Fn | None = None, fill_fn: Fn | None = None) -> OrderOutcome:
    """Lead time before any expedite (the fixed `expedite` applies later) and the fill ratio.

    `delay_fn` returns a delay in weeks per row, e.g. MLPOperators.bind_lead_time (most likely
    class) or a Monte Carlo draw (heads.sample_delay) in Phase 6 rollouts.
    """
    rows = ctx.bought
    feats = leadtime_features(ordered, quote, record, weekly_requirement, freight, fuel, ctx)
    delay = delay_fn(feats) if delay_fn is not None else torch.zeros_like(ordered[..., rows])
    fill = fill_fn(feats).clamp(0, 1) if fill_fn is not None else torch.ones_like(ordered[..., rows])
    lead_rows = torch.clamp(torch.round(quote[..., rows] + delay), min=1.0)
    lead = torch.ones_like(ordered).index_copy(-1, rows, lead_rows.to(ordered.dtype))
    return OrderOutcome(lead, torch.ones_like(ordered).index_copy(-1, rows, fill.to(ordered.dtype)))


def lead_time_from_delay(quote: np.ndarray, delay: np.ndarray) -> np.ndarray:
    """Whole weeks, at least one week after placement (numpy twin of run_lead_time's rounding)."""
    return np.maximum(1, np.rint(np.asarray(quote) + np.asarray(delay))).astype(int)
