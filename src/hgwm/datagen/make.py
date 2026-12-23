"""Production: execute the frozen plan, ration scarce materials, apply throughput and yield.

Made components land after make lead time + transfer; when the line is overloaded
a lot may take extra weeks (planned vs actual completion is logged).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from hgwm.datagen.planning import take_plan
from hgwm.datagen.policy_rules import allocation_weights
from hgwm.datagen.state import (SimContext, SimState, WipLot, add_counts, frozen, overtime_units,
                                 priority_factor)


@dataclass(frozen=True)
class LineOutcome:
    consumed: Mapping[str, int]
    produced: Mapping[str, int]          # finished goods into stock this week
    limited_by: frozenset[str]           # materials that cut a plan this week
    production_rows: tuple[tuple, ...]
    yield_rows: tuple[tuple, ...]
    allocation_rows: tuple[tuple, ...]
    order_rows: tuple[tuple, ...]        # production orders (made components)
    capacity_row: tuple


def produce_on_line(state: SimState, t: int, line: str, ctx: SimContext) -> tuple[SimState, LineOutcome]:
    state, outcomes = produce_lines(state, t, (line,), ctx)
    return state, outcomes[0]


def produce_lines(state: SimState, t: int, lines: tuple[str, ...],
                  ctx: SimContext) -> tuple[SimState, tuple[LineOutcome, ...]]:
    """Run a group of lines that draw on the same stock in one week.

    Plans are cut to each line's capacity, then scarce materials are rationed jointly
    across every product of the group (planners allocate a shared part plant-wide, not
    line by line). With one line per group this is the original per-line behaviour.
    """
    i = ctx.tl.index(t)
    prep = {}
    for line in lines:
        overtime = overtime_units(state, line, t)          # S&OP overtime in force
        cap = int(ctx.exo.capacity[line][i]) + overtime     # available after any outage, plus overtime
        state, plan = take_plan(state, t, line, ctx)
        runnable, cut = _fit_capacity(plan, cap)            # an unplanned stoppage cuts the frozen plan
        priority = {p: float(ctx.exo.priority[p][i]) * priority_factor(state, p, t) for p in ctx.net.makes[line]}
        if ctx.policy is not None and ctx.policy.allocation_rule != "logged_priority":
            priority = policy_weights(state, t, ctx, runnable, priority)
        prep[line] = (overtime, cap, plan, runnable, cut, priority)
    group_runnable = {p: q for line in lines for p, q in prep[line][3].items()}
    group_priority = {p: w for line in lines for p, w in prep[line][5].items()}
    group_alloc, group_limiting = ration_materials(group_runnable, state.on_hand, ctx.net.children, group_priority)

    outcomes, consumed_all, produced_all, lots_all = [], {}, {}, []
    wear = dict(state.line_wear)
    for line in lines:
        overtime, cap, plan, runnable, cut, priority = prep[line]
        products = ctx.net.makes[line]
        alloc = {p: group_alloc[p] for p in products}
        limiting = {p: group_limiting[p] or ("capacity" if cut[p] else "") for p in products}
        started = _apply_efficiency(alloc, cap, float(ctx.exo.efficiency[line][i]), ctx)
        if ctx.trace is not None:
            record = {"week": t, "line": line, "cap": cap, "plan": dict(plan), "runnable": dict(runnable),
                      "on_hand": dict(state.on_hand), "priority": priority,
                      "boost": {p: priority_factor(state, p, t) for p in products},
                      "alloc": dict(alloc), "started": dict(started)}
            if len(lines) > 1:                          # joint rationing: what was rationed together
                record |= {"group_runnable": dict(group_runnable), "group_priority": dict(group_priority)}
            ctx.trace("line", record)
        consumed: dict[str, int] = {}
        for p, n in started.items():
            for child, qty in ctx.net.children.get(p, ()):
                consumed[child] = consumed.get(child, 0) + n * qty
        yields = {p: float(ctx.exo.yield_[p][i]) for p in products}
        good = {p: int(round(started[p] * yields[p])) for p in products}
        produced = {p: good[p] for p in products if p in ctx.net.finished}
        lots, wear[line] = _new_lots(products, plan, good, yields, alloc, cap, t, i, ctx,
                                     state.line_wear.get(line, 0.0))
        for k, v in consumed.items():
            consumed_all[k] = consumed_all.get(k, 0) + v
        produced_all.update(produced)
        lots_all.extend(lots)
        outcomes.append(LineOutcome(
            consumed=frozen(consumed), produced=frozen(produced),
            limited_by=frozenset(m for m in limiting.values() if m),
            production_rows=tuple((t, p, line, plan[p], good[p], round(yields[p], 3)) for p in products),
            yield_rows=tuple((t, p, round(yields[p], 3)) for p in products),
            allocation_rows=tuple((t, line, p, plan[p], alloc[p], limiting[p], started[p]) for p in products),
            order_rows=tuple((lot.start_week, lot.sku, line, lot.plan, lot.qty, lot.planned_arrival,
                              lot.arrival_week) for lot in lots),
            capacity_row=(t, line, int(ctx.exo.installed_capacity[line][i]), int(sum(started.values())), cap,
                          overtime),
        ))
    on_hand = add_counts(add_counts(state.on_hand, consumed_all, sign=-1), produced_all)
    if ctx.cfg.operations.make_lt_stretch.wear_probability <= 0:
        wear = dict(state.line_wear)                    # H5 off: no wear state
    return (replace(state, on_hand=on_hand, wip=state.wip + tuple(lots_all), line_wear=MappingProxyType(wear)),
            tuple(outcomes))


def policy_weights(state: SimState, t: int, ctx: SimContext, plan: Mapping[str, int],
                   logged: Mapping[str, float]) -> dict[str, float]:
    """E1: the policy's rationing weights for one line's products."""
    oldest = {}
    for lot in state.backlog_lots:
        oldest[lot.sku] = max(oldest.get(lot.sku, 0), t - lot.created_week)
    solar = frozenset(ctx.cfg.groups.get("solar", ()))
    return allocation_weights(ctx.policy.allocation_rule, dict(plan), dict(logged), solar, oldest,
                              frozenset(ctx.net.finished))


def _fit_capacity(plan: Mapping[str, int], cap: int) -> tuple[dict[str, int], dict[str, bool]]:
    """Scale the plan down to the capacity actually available this week."""
    total = sum(plan.values())
    if total <= cap:
        return dict(plan), {p: False for p in plan}
    fitted = {p: int(q * cap / total) for p, q in plan.items()}
    return fitted, {p: fitted[p] < plan[p] for p in plan}


def ration_materials(plan: Mapping[str, int], on_hand: Mapping[str, int],
                     children: Mapping[str, tuple[tuple[str, int], ...]],
                     priority: Mapping[str, float]) -> tuple[dict[str, int], dict[str, str]]:
    """Cut plans to what materials allow; scarce material goes by priority weight.

    Weighted water-filling per material: product p receives min(plan, floor(theta*w_p))
    with the largest theta that fits; leftover units go to the highest-priority
    product that can still use them.
    """
    alloc, limiting = dict(plan), {p: "" for p in plan}
    materials = sorted({c for p in plan for c, _ in children.get(p, ())})
    for m in materials:
        use = {p: q for p in alloc for c, q in children.get(p, ()) if c == m and alloc[p] > 0}
        avail = int(on_hand.get(m, 0))
        if sum(alloc[p] * q for p, q in use.items()) <= avail:
            continue
        cut = _water_fill({p: alloc[p] for p in use}, use, priority, avail)
        for p in use:
            if cut[p] < alloc[p]:
                limiting[p] = m
            alloc[p] = cut[p]
    return alloc, limiting


def _new_lots(products, plan, good, yields, alloc, cap, t, i, ctx: SimContext,
              wear: float = 0.0) -> tuple[tuple[WipLot, ...], float]:
    """New WIP lots and the line's updated wear (data v3.1, H5)."""
    stretch = ctx.cfg.operations.make_lt_stretch
    overloaded = cap > 0 and sum(alloc.values()) / cap >= stretch.utilization
    p_stretch = (stretch.probability if overloaded else 0.0) + stretch.wear_probability * wear
    lots = []
    for p in products:
        if p in ctx.net.finished or good[p] <= 0:
            continue
        planned = t + ctx.net.lead_eff[p]
        extra = stretch.extra_weeks if ctx.exo.stretch_u[p][i] < p_stretch else 0
        lots.append(WipLot(p, t, plan[p], good[p], round(yields[p], 3), planned, planned + extra))
    new_wear = stretch.wear_decay * wear + (1 - stretch.wear_decay) * float(overloaded)
    return tuple(lots), new_wear


def _apply_efficiency(alloc: Mapping[str, int], cap: int, noise: float, ctx: SimContext) -> dict[str, int]:
    eff = ctx.cfg.operations.efficiency
    util = sum(alloc.values()) / cap if cap > 0 else 0.0
    congestion = eff.congestion_loss * max(0.0, util - eff.congestion_start) / (1 - eff.congestion_start)
    rate = float(np.clip(noise - congestion, eff.floor, 1.0))
    return {p: min(n, int(round(n * rate))) for p, n in alloc.items()}


def _water_fill(alloc: Mapping[str, int], qty: Mapping[str, int], priority: Mapping[str, float],
                avail: int) -> dict[str, int]:
    def take(theta: float) -> dict[str, int]:
        return {p: min(alloc[p], int(theta * priority[p])) for p in alloc}

    def used(a: Mapping[str, int]) -> int:
        return sum(a[p] * qty[p] for p in a)

    lo, hi = 0.0, max(alloc[p] / priority[p] for p in alloc) + 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if used(take(mid)) <= avail else (lo, mid)
    out = take(lo)
    for p in sorted(alloc, key=lambda p: -priority[p]):     # hand out the remainder
        extra = min(alloc[p] - out[p], (avail - used(out)) // qty[p])
        out[p] += max(0, extra)
    return out
