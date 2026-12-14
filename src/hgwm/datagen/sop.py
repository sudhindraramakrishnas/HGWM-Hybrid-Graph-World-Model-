"""Monthly S&OP: align demand and supply, then agree a consensus plan.

At the end of the last week of each month:
  1. Gap check: project supply against the UNCONSTRAINED forecast (por.project_supply).
  2. Supply levers, cheapest first, each pulled with probability `act_probability`
     (planners do not always act):
       reallocate  give the SKU with the larger shortfall value rationing priority
       expedite    pull in the next open order of a short bought part by one week
       overtime    add capacity on a line whose planned load was cut, for N weeks
  3. Demand side: re-project with the levers in force;
       trim        cut the consensus by the remaining shortfall (capped share)
       raise       build ahead of a forecast ramp when the line has spare capacity
  4. The consensus becomes an adjustment (consensus - forecast) that planning and MRP
     use until the next cycle. Actual customer demand never changes.
Every decision is logged with its quantity, weeks, cost and reason.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from hgwm.datagen.por import demand_plan, project_supply
from hgwm.datagen.state import SimContext, SimState, frozen

LEVERS = ("reallocate", "expedite", "overtime", "trim", "raise")


@dataclass(frozen=True)
class SopLog:
    cycles: tuple[tuple, ...]       # tx_sop_cycles rows
    decisions: tuple[tuple, ...]    # tx_sop_decisions rows
    consensus: tuple[tuple, ...]    # tx_consensus_snapshots rows
    expedites: tuple[tuple, ...]    # tx_expedites rows (source = "sop")


class _Judgement:
    """Sequential draws from this week's pre-drawn uniforms (deterministic per seed)."""

    def __init__(self, u: np.ndarray) -> None:
        self.u, self.k = u, 0

    def next(self) -> float:
        value = float(self.u[self.k % len(self.u)])
        self.k += 1
        return value


def is_cycle_week(ctx: SimContext, t: int) -> bool:
    return bool(ctx.cfg.sop.enabled and ctx.month_end[ctx.tl.index(t)])


def run_sop(state: SimState, t: int, ctx: SimContext) -> tuple[SimState, SopLog]:
    spec = ctx.cfg.sop
    i = ctx.tl.index(t)
    judge = _Judgement(ctx.exo.sop_u[i])
    unconstrained = demand_plan(ctx, t, None)
    before = project_supply(state, t, ctx, unconstrained, spec.horizon_weeks)
    weeks = before.weeks
    fc = {p: np.array([unconstrained(p, w) for w in weeks]) for p in ctx.net.finished}
    decisions: list[tuple] = []
    expedites: list[tuple] = []

    short_fg = [p for p in ctx.net.finished if _share(before.shortfall(p), fc[p]) >= spec.shortfall_trigger]
    state = _reallocate(state, t, ctx, short_fg, before, judge, decisions)
    state = _expedite(state, t, ctx, before, judge, decisions, expedites)
    state = _overtime(state, t, ctx, before, short_fg, judge, decisions)

    after = project_supply(state, t, ctx, unconstrained, spec.horizon_weeks)
    consensus = {p: fc[p].copy() for p in ctx.net.finished}
    trimmed, raised = {}, {}
    for p in ctx.net.finished:
        if _share(after.shortfall(p), fc[p]) >= spec.shortfall_trigger and judge.next() < spec.act_probability:
            consensus[p], trimmed[p] = _trim(fc[p], after.balance[p], spec.trim.max_share)
            decisions.append((t, "trim", p, round(trimmed[p], 1), weeks[0], weeks[-1], 0.0,
                              f"{after.shortfall(p):.0f} units still projected short after supply levers"))
        elif after.shortfall(p) == 0:
            consensus[p], raised[p] = _raise(p, fc[p], after, ctx, judge, weeks, t, decisions)

    delta = {k: v for k, v in state.consensus_delta.items() if k[1] <= t}       # keep history only
    delta.update({(p, w): float(consensus[p][k] - fc[p][k])
                  for p in ctx.net.finished for k, w in enumerate(weeks) if consensus[p][k] != fc[p][k]})
    state = replace(state, consensus_delta=frozen(delta))

    cycles = tuple((t, p, round(float(fc[p].sum()), 1), round(float(consensus[p].sum()), 1),
                    round(before.shortfall(p), 1), round(after.shortfall(p), 1),
                    round(trimmed.get(p, 0.0), 1), round(raised.get(p, 0.0), 1),
                    sum(1 for d in decisions if d[2] == p or d[1] in ("expedite", "overtime")))
                   for p in ctx.net.finished)
    snapshots = tuple((t, w, k + 1, p, round(float(fc[p][k]), 2), round(float(consensus[p][k]), 2))
                      for p in ctx.net.finished for k, w in enumerate(weeks))
    return state, SopLog(cycles, tuple(decisions), snapshots, tuple(expedites))


def _share(short: float, forecast: np.ndarray) -> float:
    total = float(forecast.sum())
    return short / total if total > 0 else 0.0


# --------------------------------------------------------------------------- supply levers

def _reallocate(state, t, ctx, short_fg, plan, judge, decisions) -> SimState:
    if not short_fg or judge.next() >= ctx.cfg.sop.act_probability:
        return state
    cost = ctx.cfg.network.skus
    favoured = max(short_fg, key=lambda p: plan.shortfall(p) * cost[p].unit_cost)
    spec = ctx.cfg.sop.reallocate
    boost = dict(state.priority_boost)
    boost[favoured] = (t + spec.weeks, spec.priority_factor)
    decisions.append((t, "reallocate", favoured, spec.priority_factor, t + 1, t + spec.weeks, 0.0,
                      f"scarce materials go first to {favoured} (larger shortfall value)"))
    return replace(state, priority_boost=frozen(boost))


def _expedite(state, t, ctx, plan, judge, decisions, expedites) -> SimState:
    spec = ctx.cfg.operations.expedite
    open_pos = state.open_pos
    for sku in ctx.net.bought:
        if plan.shortfall(sku) <= 0 or judge.next() >= ctx.cfg.sop.act_probability:
            continue
        candidates = [po for po in open_pos if po.sku == sku and not po.expedited
                      and po.week_placed < t and po.arrival_week >= t + 2]
        if not candidates:
            continue
        target = min(candidates, key=lambda po: (po.arrival_week, po.week_placed))
        moved = replace(target, arrival_week=target.arrival_week - 1, expedited=True)
        cost = round(target.qty_ordered * ctx.cfg.network.skus[sku].unit_cost * spec.cost_rate + spec.fixed_cost, 2)
        open_pos = tuple(moved if po is target else po for po in open_pos)
        expedites.append((t, sku, target.supplier, target.promised_week, target.qty_ordered,
                          target.arrival_week, moved.arrival_week, cost, target.po_id, "sop"))
        decisions.append((t, "expedite", sku, target.qty_ordered, moved.arrival_week, moved.arrival_week, cost,
                          f"{plan.shortfall(sku):.0f} {sku} projected short; {target.po_id} pulled in one week"))
    return replace(state, open_pos=open_pos)


def _overtime(state, t, ctx, plan, short_fg, judge, decisions) -> SimState:
    spec = ctx.cfg.sop.overtime
    overtime = dict(state.overtime)
    i = ctx.tl.index(t)
    for line, products in ctx.net.makes.items():
        active = overtime.get(line, (0, -1, 0))[1] >= t + 1
        bound = float(plan.unmet_load[line][:8].sum()) > 0
        needed = any(p in short_fg or plan.shortfall(p) > 0 for p in products)
        if active or not (bound and needed) or judge.next() >= ctx.cfg.sop.act_probability:
            continue
        units = int(round(spec.uplift * float(ctx.exo.installed_capacity[line][min(i + 1, len(ctx.tl.ts) - 1)])))
        overtime[line] = (t + 1, t + spec.weeks, units)
        decisions.append((t, "overtime", line, units, t + 1, t + spec.weeks,
                          round(units * spec.weeks * spec.cost_per_unit, 2),
                          f"{line} planned load cut by capacity; +{units}/wk for {spec.weeks} weeks"))
    return replace(state, overtime=frozen(overtime))


# --------------------------------------------------------------------------- consensus

def _trim(forecast: np.ndarray, balance: np.ndarray, max_share: float) -> tuple[np.ndarray, float]:
    """Remove each week's new projected deficit from the plan, never more than max_share of it."""
    deficit = np.maximum(0.0, -balance)
    new = np.diff(np.concatenate([[0.0], deficit])).clip(min=0)
    cut = np.minimum(new, max_share * forecast)
    return forecast - cut, float(cut.sum())


def _raise(p, forecast, plan, ctx, judge, weeks, t, decisions) -> tuple[np.ndarray, float]:
    spec = ctx.cfg.sop.raise_
    near, later = forecast[:4].mean(), forecast[4:].mean()
    line = ctx.net.line_of[p]
    load, cap = plan.line_load[line][:4], plan.line_capacity[line][:4]
    util = float(load.sum() / cap.sum()) if cap.sum() > 0 else 1.0
    if near <= 0 or later / near - 1 < spec.ramp_threshold or util >= spec.spare_utilization:
        return forecast, 0.0
    if judge.next() >= ctx.cfg.sop.act_probability:
        return forecast, 0.0
    share = spec.share[0] + judge.next() * (spec.share[1] - spec.share[0])
    out = forecast.copy()
    out[:spec.weeks] = forecast[:spec.weeks] * (1 + share)
    added = float((out - forecast).sum())
    decisions.append((t, "raise", p, round(added, 1), weeks[0], weeks[spec.weeks - 1], 0.0,
                      f"forecast ramps {later / near - 1:+.0%} after 4 weeks and {line} is at {util:.0%}; "
                      f"build ahead +{share:.0%}"))
    return out, added
