"""E1/E2: run the generator (the true world) under a planning policy from a saved start week.

  base_run        one logged run of a dataset (identical to the generated data) that keeps the
                  state at the chosen start weeks and the monthly S&OP decisions of every week
  policy_step     one week under a policy (hgwm.datagen.policy_rules). Same order as
                  simulate.step except:
                    - orders are decided at the START of the week (after arrivals and expedites),
                      on a projected view: stock minus what this week's frozen plans will use.
                      The world model must know the week's orders before it predicts the week,
                      so both sides decide this way.
                    - the monthly S&OP is not re-run: its decisions (consensus, overtime,
                      priority boosts) are copied from the logged run, the same for every policy.
                      Its expedites are replayed by part at the start of the next week
                      (supply.replay_sop_expedites), on both sides.
                    - no plan-of-record or log tables are written; one record row per item-week.
  run_policy      13 (or H) policy weeks from a saved start state
  with_tender     the stress condition: an unannounced extra share of solar-pump demand

Everything random comes from the dataset's pre-drawn exogenous arrays, so two policies from the
same start see the same suppliers, yields and customers (paired random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from hgwm.datagen.customers import ship_finished
from hgwm.datagen.decisions import decision_features
from hgwm.datagen.make import produce_lines
from hgwm.datagen.planning import plan_line, review_safety_stock, start_boost
from hgwm.datagen.policy_rules import PolicyRule
from hgwm.datagen.simulate import initial_state, step
from hgwm.datagen.sop import is_cycle_week
from hgwm.datagen.state import SimContext, SimState, add_counts, frozen
from hgwm.datagen.supply import (delay_open_orders, expedite_orders, order_quantities, place_orders,
                                 replay_sop_expedites,
                                 receive_arrivals)


@dataclass(frozen=True)
class SopFields:
    consensus_delta: Mapping
    overtime: Mapping
    priority_boost: Mapping
    expedite_skus: tuple[str, ...] = ()     # parts the logged S&OP expedited this week (cycle weeks)


@dataclass(frozen=True)
class BaseRun:
    snapshots: Mapping[int, SimState]       # state at the close of each start week
    sop: Mapping[int, SopFields]            # S&OP decisions in force after each week


def base_run(ctx: SimContext, starts, last_week: int | None = None, decisions: list | None = None) -> BaseRun:
    """The logged run (no policy) up to `last_week`, keeping start states and S&OP fields.
    `decisions` receives the logged order decisions' features (hgwm.datagen.decisions)."""
    if ctx.policy is not None:
        raise ValueError("the base run uses the logged rules (ctx.policy must be None)")
    wanted = set(int(s) for s in starts)
    last = int(ctx.tl.ts[-1]) if last_week is None else last_week
    state = initial_state(ctx)
    snaps, sop = {}, {}
    for t in (int(x) for x in ctx.tl.ts):
        if t > last:
            break
        state, logs = step(state, t, ctx, decisions if t >= 1 else None)
        sop[t] = SopFields(state.consensus_delta, state.overtime, state.priority_boost,
                           tuple(r[1] for r in logs["expedites"] if r[-1] == "sop"))
        if t in wanted:
            snaps[t] = state
    missing = wanted - set(snaps)
    if missing:
        raise ValueError(f"start weeks outside the run: {sorted(missing)}")
    return BaseRun(MappingProxyType(snaps), MappingProxyType(sop))


# --------------------------------------------------------------------------- one policy week

def planned_use_view(state: SimState, t: int, ctx: SimContext) -> SimState:
    """Stock minus what this week's frozen plans will consume; this week's plans taken off the queue
    (as production does before the logged order step)."""
    use: dict[str, int] = {}
    keep = {}
    for (p, w), q in state.plan_queue.items():
        if w == t:
            for child, qty in ctx.net.children.get(p, ()):
                use[child] = use.get(child, 0) + int(q) * qty
        else:
            keep[(p, w)] = q
    return replace(state, on_hand=add_counts(state.on_hand, use, sign=-1), plan_queue=frozen(keep))


def policy_step(state: SimState, t: int, ctx: SimContext, sop: SopFields,
                prev: SopFields | None = None) -> tuple[SimState, list[dict]]:
    """`prev`: last week's logged S&OP fields; its expedites are replayed now."""
    i = ctx.tl.index(t)
    state = delay_open_orders(state, t, ctx)
    state = review_safety_stock(state, t, ctx)
    state, _, inflow = receive_arrivals(state, t)
    state, exp_rows = expedite_orders(state, t, ctx)
    if prev is not None and prev.expedite_skus:
        state, sop_rows = replay_sop_expedites(state, t, ctx, prev.expedite_skus)
        exp_rows = exp_rows + sop_rows
    view = planned_use_view(state, t, ctx)
    decided = order_quantities(view, t, ctx)
    ordered, usual = {s: d[0] for s, d in decided.items()}, {s: d[2] for s, d in decided.items()}
    state, _ = place_orders(state, t, ctx, decide_on=view)
    features = decision_features(view, t, ctx, ordered, {r[1] for r in exp_rows})

    limited: set[str] = set()
    started: dict[str, int] = {}
    plans: dict[str, int] = {}
    for group in ctx.net.line_groups:
        state, outs = produce_lines(state, t, group, ctx)
        for out in outs:
            limited |= out.limited_by
            started.update({r[2]: r[6] for r in out.allocation_rows})
            plans.update({r[2]: r[3] for r in out.allocation_rows})
    state, ship = ship_finished(state, t, ctx)
    state = start_boost(state, ship.short_skus | limited, t, ctx)
    if is_cycle_week(ctx, t):
        state = replace(state, consensus_delta=sop.consensus_delta, overtime=sop.overtime,
                        priority_boost=sop.priority_boost)
    for line in ctx.net.line_order:
        state = plan_line(state, t, line, ctx)
    return state, _records(state, t, i, ctx, ship, ordered, exp_rows, features, started, inflow, plans, usual)


def _in_transit(state: SimState) -> dict[str, float]:
    """Units on their way into stock: what open orders will deliver + good units in process."""
    out: dict[str, float] = {}
    for sku, qty in [(po.sku, po.qty_to_receive) for po in state.open_pos] + [(w.sku, w.qty) for w in state.wip]:
        out[sku] = out.get(sku, 0.0) + float(qty)
    return out


def _records(state, t, i, ctx, ship, ordered, exp_rows, features, started, inflow, plans=None, usual=None) -> list[dict]:
    """One row per item. `plan` (production plan this week) and `expedited_placed` (placement weeks
    of the orders expedited this week) let a model replay these exact decisions (E1); `usual_order`
    is the size the supplier judges this week's order against (hgwm.datagen.fixed_run)."""
    by_fg = {r[1]: r for r in ship.rows}
    in_transit = _in_transit(state)
    exp, placed = {}, {}
    for r in exp_rows:
        n, cost = exp.get(r[1], (0, 0.0))
        exp[r[1]] = (n + 1, cost + float(r[7]))
        placed.setdefault(r[1], []).append(int(str(r[-2]).rsplit("-", 1)[1]))
    rows = []
    for s in ctx.net.skus:
        fg = by_fg.get(s)
        n_exp, exp_cost = exp.get(s, (0, 0.0))
        row = {"week": t, "sku": s, "on_hand": float(state.on_hand[s]), "backlog": float(state.backlog(s)),
               "demand": float(fg[2]) if fg else 0.0, "shipped": float(fg[3]) if fg else 0.0,
               "shortfall": float(fg[5]) if fg else 0.0, "cancelled": float(fg[8]) if fg else 0.0,
               "ordered": float(ordered.get(s, 0)), "n_orders": int(s in ordered),
               "expedites": n_exp, "expedite_cost": exp_cost, "started": float(started.get(s, 0)),
               "receipts": float(inflow.get(s, 0)), "in_transit": in_transit.get(s, 0.0),
               "plan": float((plans or {}).get(s, 0)), "expedited_placed": tuple(sorted(placed.get(s, ()))),
               "usual_order": float((usual or {}).get(s, 0.0))}
        row.update(features.get(s, {}))
        rows.append(row)
    return rows


def overtime_rows(state: SimState, t: int, ctx: SimContext) -> list[dict]:
    from hgwm.datagen.state import overtime_units
    return [{"week": t, "line": line, "overtime_units": float(overtime_units(state, line, t))}
            for line in ctx.net.makes]


def run_policy(ctx: SimContext, start: SimState, t0: int, horizon: int, rule: PolicyRule,
               base: BaseRun) -> tuple[list[dict], list[dict]]:
    """Item-week records and line-week overtime records of weeks t0+1 .. t0+horizon."""
    pctx = replace(ctx, policy=replace(rule, anchor_week=t0 + 1))
    state, rows, ot = start, [], []
    for t in range(t0 + 1, t0 + horizon + 1):
        ot += overtime_rows(state, t, pctx)
        prev = base.sop[t - 1] if t > t0 + 1 else None    # the start state already holds t0's S&OP
        state, week = policy_step(state, t, pctx, base.sop[t], prev)
        rows += week
    return rows, ot


# --------------------------------------------------------------------------- stress condition

def with_tender(ctx: SimContext, t0: int, skus, uplift: float, first: int, last: int) -> SimContext:
    """Demand of `skus` x (1 + uplift) in weeks t0+first .. t0+last (forecasts unchanged: unannounced)."""
    demand = dict(ctx.exo.demand)
    lo, hi = ctx.tl.index(t0 + first), ctx.tl.index(t0 + last)
    for s in skus:
        d = np.array(demand[s], copy=True)
        d[lo:hi + 1] = np.round(d[lo:hi + 1] * (1 + uplift)).astype(d.dtype)
        demand[s] = d
    return replace(ctx, exo=replace(ctx.exo, demand=MappingProxyType(demand)))


def seed_context(cfg, calib, seed: int) -> SimContext:
    """The simulation context of one generated seed (same draws as hgwm.datagen.generate)."""
    from hgwm.datagen.calendar import Timeline
    from hgwm.datagen.demand import demand_and_forecast
    from hgwm.datagen.events import calendar_for_seed
    from hgwm.datagen.exogenous import build_exogenous, misc_supplier_lead_times
    from hgwm.datagen.generate import rng_streams
    from hgwm.datagen.simulate import make_context

    rngs = rng_streams(seed)
    tl = Timeline(weeks=cfg.run.weeks, burn_in=cfg.run.burn_in_weeks, start_date=cfg.run.start_date)
    events = calendar_for_seed(cfg, seed, rngs["events"], tl)
    demand = demand_and_forecast(cfg, calib, tl, events, rngs["demand"], rngs["forecast"],
                                 rngs["demand_persistence"], rngs["forecast_bias"])
    misc_lt = misc_supplier_lead_times(cfg, rngs["network"])
    return make_context(cfg, tl, build_exogenous(cfg, tl, events, demand, misc_lt, rngs))
