"""Fixed bookkeeping: exact, parameter-free state arithmetic. [DOC §4.4, Appendix B]

Pure functions on tensors with any leading batch dims. They never clamp to hide
an error: an input that would lose units or drive stock negative raises
BookkeepingError. Learned operators (Phase 5) only produce the quantities these
functions apply (allocation, started units, yield, lead times).

Pipeline convention: at the close of week t, pipeline[..., j] arrives in week t+1+j.
"""
from __future__ import annotations

import torch

from hgwm.transition.network import WMNetwork
from hgwm.transition.state import BookkeepingError

TOL = 1e-6


def _check(ok: torch.Tensor, message: str) -> None:
    """Raise BookkeepingError unless every element of `ok` is True."""
    if not bool(torch.all(ok)):
        raise BookkeepingError(message)


# --------------------------------------------------------------------------- BOM

def explode_bom(plan: torch.Tensor, net: WMNetwork) -> torch.Tensor:
    """Direct component requirement of a production plan: req[c] = sum_p Q[c, p] * plan[p]."""
    return plan @ net.qty_per.to(plan.dtype).T


def explode_full(plan: torch.Tensor, net: WMNetwork) -> torch.Tensor:
    """Requirement at every level below the plan (for MRP / the planner)."""
    total, level = torch.zeros_like(plan), plan
    for _ in range(net.n):
        level = explode_bom(level, net)
        if not bool(torch.any(level != 0)):
            return total
        total = total + level
    raise BookkeepingError("BOM explosion did not terminate (cycle in qty_per)")


# --------------------------------------------------------------------------- pipeline

def pipeline_advance(pipeline: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Start of a new week: bucket 0 arrives, everything else moves one week closer."""
    arrivals = pipeline[..., 0]
    shifted = torch.cat([pipeline[..., 1:], torch.zeros_like(pipeline[..., :1])], dim=-1)
    return arrivals, shifted


def schedule(qty: torch.Tensor, lead_time: torch.Tensor, horizon: int) -> torch.Tensor:
    """[..., N] quantities arriving `lead_time` weeks after this week -> [..., N, L] buckets."""
    lead = lead_time.round().long()
    active = qty != 0
    _check(~active | ((lead >= 1) & (lead <= horizon)),
           f"lead time must be 1..{horizon} weeks for every non-zero quantity")
    idx = (lead.clamp(1, horizon) - 1).unsqueeze(-1)
    out = torch.zeros(*qty.shape, horizon, dtype=qty.dtype)
    return out.scatter(-1, idx, qty.unsqueeze(-1))


def dispatch_orders(pipeline: torch.Tensor, ordered: torch.Tensor, fill_ratio: torch.Tensor,
                    lead_time: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Place purchase orders: the deliverable quantity enters its arrival bucket.

    Returns (new pipeline, supplier_short) with ordered = delivered + supplier_short.
    """
    _check((ordered >= -TOL) & (fill_ratio >= 0) & (fill_ratio <= 1 + TOL),
           "orders must be >= 0 and fill ratios in [0, 1]")
    delivered = ordered * fill_ratio
    return pipeline + schedule(delivered, lead_time, pipeline.shape[-1]), ordered - delivered


def expedite(pipeline: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
    """Pull `moves[..., j]` units from bucket j into bucket j-1 (one week earlier)."""
    _check(moves[..., 0].abs() <= TOL, "cannot expedite what arrives next week")
    _check((moves >= -TOL) & (moves <= pipeline + TOL), "expedite more than is in the pipeline")
    earlier = torch.cat([moves[..., 1:], torch.zeros_like(moves[..., :1])], dim=-1)
    return pipeline - moves + earlier


# --------------------------------------------------------------------------- stock

def availability(on_hand: torch.Tensor, arrivals: torch.Tensor) -> torch.Tensor:
    return on_hand + arrivals


def consume(on_hand: torch.Tensor, started: torch.Tensor, net: WMNetwork) -> tuple[torch.Tensor, torch.Tensor]:
    """Subtract components used by `started` units. Returns (new on hand, consumed)."""
    _check(started >= -TOL, "started quantities must be non-negative")
    used = explode_bom(started, net)
    after = on_hand - used
    _check(after >= -TOL, "consumption exceeds stock on hand")
    return after, used


def add_output(on_hand: torch.Tensor, pipeline: torch.Tensor, good: torch.Tensor,
               wip_lead: torch.Tensor, net: WMNetwork) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Finished goods go into stock now; made components enter WIP for `wip_lead` weeks.

    Returns (on hand, pipeline, produced-into-stock).
    """
    _check(good >= -TOL, "good output must be non-negative")
    _check((good.abs() <= TOL) | net.is_make, "only made items have output")
    zero = torch.zeros_like(good)
    produced = torch.where(net.is_finished, good, zero)
    wip = torch.where(net.is_component_make, good, zero)
    return on_hand + produced, pipeline + schedule(wip, wip_lead, pipeline.shape[-1]), produced


def apply_yield(started: torch.Tensor, yield_frac: torch.Tensor, whole_units: bool = False) -> torch.Tensor:
    _check((yield_frac >= -TOL) & (yield_frac <= 1 + TOL), "yield must be in [0, 1]")
    good = started * yield_frac
    return torch.round(good) if whole_units else good


# --------------------------------------------------------------------------- feasibility

def capacity_bound(plan: torch.Tensor, capacity: torch.Tensor, net: WMNetwork,
                   whole_units: bool = False) -> torch.Tensor:
    """Cut each line's plan proportionally to its available capacity [..., R]."""
    line_of = net.line_of.to(plan.dtype)
    load = plan @ line_of                                                    # [..., R]
    factor = torch.where(load > capacity, capacity / load.clamp_min(TOL), torch.ones_like(load))
    out = plan * (factor @ line_of.T + (1 - line_of.sum(dim=1)))           # unmade rows keep 1
    return torch.floor(out + TOL) if whole_units else out


def proportional_allocation(plan: torch.Tensor, available: torch.Tensor, net: WMNetwork,
                            whole_units: bool = False) -> torch.Tensor:
    """Approved fallback rationing rule (and the G2 baseline).

    A scarce component is shared in proportion to each product's requirement; a
    product gets the smallest share over the components it needs. The result never
    needs more of any component than is available, and never exceeds the plan.
    """
    _check((plan >= -TOL) & (available >= -TOL), "plan and availability must be non-negative")
    req = explode_bom(plan, net)                                             # [..., N] per component
    share = torch.where(req > available, available / req.clamp_min(TOL), torch.ones_like(req))
    uses = (net.qty_per > 0).T                                               # [N(product), N(component)]
    per_product = torch.where(uses, share.unsqueeze(-2), torch.ones_like(share).unsqueeze(-2))
    alloc = plan * per_product.min(dim=-1).values
    return torch.floor(alloc + TOL) if whole_units else alloc


def feasible_production(plan: torch.Tensor, available: torch.Tensor, capacity: torch.Tensor,
                        net: WMNetwork, whole_units: bool = False) -> torch.Tensor:
    """feasible_t(v): the fixed upper bound from capacity, then materials (generator order)."""
    return proportional_allocation(capacity_bound(plan, capacity, net, whole_units),
                                   available, net, whole_units)


# --------------------------------------------------------------------------- conservation

def stock_residual(opening: torch.Tensor, closing: torch.Tensor, receipts: torch.Tensor,
                   produced: torch.Tensor, consumed: torch.Tensor, shipped: torch.Tensor) -> torch.Tensor:
    """opening + receipts + produced - consumed - shipped - closing (0 when conserved)."""
    return opening + receipts + produced - consumed - shipped - closing


def tolerance(dtype: torch.dtype) -> float:
    """Allowed rounding residual in units: exact in float64, 1/100 unit in float32 / lower."""
    return TOL if dtype == torch.float64 else 1e-2


def assert_conserved(residual: torch.Tensor, what: str, tol: float | None = None) -> None:
    tol = tolerance(residual.dtype) if tol is None else tol
    worst = float(residual.abs().max()) if residual.numel() else 0.0
    if worst > tol:
        raise BookkeepingError(f"{what} not conserved: max residual {worst:.6g}")


def project_allocation(alloc_raw: torch.Tensor, available: torch.Tensor, capacity: torch.Tensor,
                       net: WMNetwork, whole_units: bool = False) -> torch.Tensor:
    """Make any proposed allocation physically possible (Phase 5 guarantee).

    A learned allocation operator proposes `alloc_raw` (e.g. a granted share x plan);
    this fixed step cuts it to line capacity, then shares scarce components in
    proportion, so the result never needs more capacity or material than exists,
    whatever the operator output. With alloc_raw = plan it IS the proportional rule.
    """
    _check(alloc_raw >= -TOL, "proposed allocation must be non-negative")
    return feasible_production(alloc_raw, available, capacity, net, whole_units)
