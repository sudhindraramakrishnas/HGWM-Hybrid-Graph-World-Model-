"""Planners' rules: safety stock, requirements, EOQ, lot rounding, frozen production plans.

Everything here uses only information available to planners at the time:
forecasts already made, observed demand, current stock, open orders and WIP.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from hgwm.datagen.state import SimContext, SimState, frozen, overtime_units


# --------------------------------------------------------------------------- requirements

def requirement(ctx: SimContext, sku: str, made_i: int, target_i: int,
                state: SimState | None = None) -> float:
    """Weekly requirement of `sku` in week `target_i`.

    Finished goods: the forecast made at `made_i`. Components (MRP): what the
    parents' frozen plans will consume that week; beyond the frozen plans, the
    parents' own requirement (ultimately the finished-goods forecast).
    """
    target_i = min(target_i, len(ctx.tl.ts) - 1)
    if sku in ctx.net.finished:
        fc = ctx.exo.forecasts.ahead(sku, made_i, target_i)
        if state is None:
            return fc
        return max(0.0, fc + state.consensus_delta.get((sku, int(ctx.tl.ts[target_i])), 0.0))
    if state is None:
        fc = ctx.exo.forecasts
        return sum(exp.get(sku, 0.0) * fc.ahead(fg, made_i, target_i) for fg, exp in ctx.net.explode.items())
    week = int(ctx.tl.ts[target_i])
    total = 0.0
    for parent, qty in ctx.net.parents.get(sku, ()):
        planned = state.plan_queue.get((parent, week))
        total += qty * (planned if planned is not None else requirement(ctx, parent, made_i, target_i, state))
    return total


def mean_requirement(ctx: SimContext, sku: str, made_i: int, first_i: int, weeks: int,
                     state: SimState | None = None) -> float:
    return float(np.mean([requirement(ctx, sku, made_i, first_i + k, state) for k in range(max(1, weeks))]))


# --------------------------------------------------------------------------- safety stock

def protection_weeks(ctx: SimContext, sku: str, i: int) -> int:
    """Replenishment time a buffer must cover: quoted LT (bought) or frozen + make LT (made)."""
    if sku in ctx.net.bought:
        return int(ctx.exo.quoted_lt[ctx.net.supplier_of[sku]][i])
    return ctx.net.lead_eff[sku] + ctx.cfg.operations.frozen_weeks[ctx.net.line_of[sku]]


def forecast_sigma(ctx: SimContext, i: int) -> dict[str, float]:
    """RMSE of one-week-ahead forecasts over the trailing window, per finished SKU."""
    inv = ctx.cfg.inventory
    lo = max(0, i - inv.error_window_weeks + 1)
    out = {}
    for fg in ctx.net.finished:
        f = ctx.exo.forecasts.lag1[fg][lo:i + 1].astype(float)
        a = ctx.exo.demand[fg][lo:i + 1].astype(float)
        if len(a) >= 4:
            out[fg] = float(np.sqrt(np.mean((f - a) ** 2)))
        else:
            out[fg] = inv.fallback_cv * float(ctx.exo.forecasts.lag1[fg][i])
    return out


def review_safety_stock(state: SimState, t: int, ctx: SimContext) -> SimState:
    inv = ctx.cfg.inventory
    if (t - int(ctx.tl.ts[0])) % inv.review_weeks != 0:
        return state
    i = ctx.tl.index(t)
    sigma_fg = forecast_sigma(ctx, max(0, i - 1))
    ss, basis = {}, {}
    for s in ctx.net.skus:
        sigma = math.sqrt(sum((exp.get(s, 0.0) * sigma_fg[fg]) ** 2 for fg, exp in ctx.net.explode.items()))
        weeks = protection_weeks(ctx, s, i)
        ss[s] = int(math.ceil(inv.z * sigma * math.sqrt(weeks)))
        basis[s] = (sigma, weeks, t)
    return replace(state, ss_base=frozen(ss), ss_basis=frozen(basis))


def safety_stock(state: SimState, sku: str, t: int, ctx: SimContext) -> int:
    """Effective safety stock, including any post-shortage over-reaction."""
    boost = ctx.cfg.inventory.overreaction.boost if t <= state.boost_until.get(sku, -10 ** 9) else 0.0
    mult = ctx.policy.safety_stock_mult if ctx.policy is not None and sku in ctx.net.bought else 1.0
    return int(math.ceil(state.ss_base[sku] * (1 + boost) * mult))


def start_boost(state: SimState, skus, t: int, ctx: SimContext) -> SimState:
    """Over-react to a stock-out — unless a boost is active or cooling down."""
    spec = ctx.cfg.inventory.overreaction
    eligible = [s for s in skus if t > state.boost_until.get(s, -10 ** 9) + spec.cooldown_weeks]
    if not eligible:
        return state
    until = dict(state.boost_until)
    until.update({s: t + spec.weeks for s in eligible})
    return replace(state, boost_until=frozen(until))


# --------------------------------------------------------------------------- sizing

def round_up(qty: float, multiple: int, minimum: int = 0) -> int:
    if qty <= 0:
        return 0
    return max(minimum, int(math.ceil(qty / multiple)) * multiple)


def eoq(ctx: SimContext, sku: str, weekly_req: float, scaled: bool = True) -> float:
    """Economic order quantity. `scaled`: times the policy's order_size_mult (E1); False gives
    today's EOQ, which the supplier judges an order's size against (_supplier_response)."""
    inv = ctx.cfg.inventory
    order_cost = ctx.cfg.network.suppliers[ctx.net.supplier_of[sku]].order_cost
    unit_cost = ctx.cfg.network.skus[sku].unit_cost
    annual = 52.0 * max(weekly_req, 0.0)
    mult = ctx.policy.order_size_mult if scaled and ctx.policy is not None else 1.0
    return mult * math.sqrt(2 * annual * order_cost / (inv.holding_rate_per_year * unit_cost)) if annual > 0 else 0.0


def cap_to_capacity(plan: dict[str, int], cap: int, batches) -> dict[str, int]:
    total = sum(plan.values())
    if total <= cap:
        return dict(plan)
    return {p: (int(q * cap / total) // batches[p]) * batches[p] for p, q in plan.items()}


# --------------------------------------------------------------------------- capacity planners see

def known_capacity_factor(ctx: SimContext, line: str, made_t: int, target_t: int) -> float:
    """Share of installed capacity planners expect at `target_t`, as known at `made_t`.

    Announced outages (festival, maintenance) are known `announced_weeks` ahead;
    unplanned ones only once they have started.
    """
    factor = 1.0
    for e in ctx.exo.outages:
        if (line in e.targets and e.week_start <= target_t <= e.week_end
                and made_t >= e.week_start - e.announced_weeks):
            factor *= 1 - e.magnitude
    return factor


def known_capacity(ctx: SimContext, line: str, made_t: int, target_t: int,
                   state: SimState | None = None) -> int:
    """Capacity planners expect: installed x known outages, plus S&OP overtime in force."""
    target_i = min(ctx.tl.index(target_t), len(ctx.tl.ts) - 1)
    base = int(ctx.exo.installed_capacity[line][target_i] * known_capacity_factor(ctx, line, made_t, target_t))
    return base + (overtime_units(state, line, target_t) if state is not None else 0)


def prebuild(ctx: SimContext, state: SimState, p: str, line: str, t: int, target_t: int) -> float:
    """Extra output to build now for known outages in the next `prebuild_weeks` weeks,
    spread over the plan weeks still left before each outage."""
    i = ctx.tl.index(t)
    extra = 0.0
    for k in range(1, ctx.cfg.line_outages.prebuild_weeks + 1):
        week = target_t + k
        loss = 1 - known_capacity_factor(ctx, line, t, week)
        if loss > 0:
            extra += requirement(ctx, p, i, ctx.tl.index(week), state) * loss / k
    return extra


# --------------------------------------------------------------------------- frozen plans

def plan_line(state: SimState, t: int, line: str, ctx: SimContext) -> SimState:
    """At the end of week t, fix the plan for week t + frozen weeks (whole batches)."""
    frozen_wk = ctx.cfg.operations.frozen_weeks[line]
    target_t = t + frozen_wk
    i = ctx.tl.index(t)
    batches = ctx.cfg.operations.batches
    plan = {}
    for p in ctx.net.makes[line]:
        # Cover requirements from next week until the new batch is available:
        # finished goods ship the week they are made; components land lead_eff later.
        last_t = target_t + (0 if p in ctx.net.finished else ctx.net.lead_eff[p])
        demand = sum(requirement(ctx, p, i, ctx.tl.index(w), state) for w in range(t + 1, last_t + 1))
        queued = sum(state.plan_queue.get((p, w), 0) for w in range(t + 1, target_t))
        wip = sum(lot.qty for lot in state.wip if lot.sku == p)
        supply = state.on_hand[p] + wip + queued - state.backlog(p)
        extra = prebuild(ctx, state, p, line, t, target_t)
        plan[p] = round_up(safety_stock(state, p, t, ctx) + demand + extra - supply, batches[p])
    plan = cap_to_capacity(plan, known_capacity(ctx, line, t, target_t, state), batches)
    queue = dict(state.plan_queue)
    queue.update({(p, target_t): q for p, q in plan.items()})
    return replace(state, plan_queue=frozen(queue))


def take_plan(state: SimState, t: int, line: str, ctx: SimContext) -> tuple[SimState, dict[str, int]]:
    plan = {p: state.plan_queue.get((p, t), 0) for p in ctx.net.makes[line]}
    queue = {k: v for k, v in state.plan_queue.items() if not (k[1] == t and k[0] in plan)}
    return replace(state, plan_queue=frozen(queue)), plan
