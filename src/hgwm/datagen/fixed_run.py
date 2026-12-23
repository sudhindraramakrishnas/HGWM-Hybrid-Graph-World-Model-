"""E1: run the generator with every decision given (orders, production plans, expedites).

The decisions are those of an earlier `run_policy` run, so nothing is re-decided when the luck
changes: with new luck (hgwm.policy.luck_floor) the spread around that run is the error left for a
model that is given the same decisions. With the original luck it reproduces that run exactly.

An expedite is applied as in a rollout: only if the order is still open and due in t+2 or later,
otherwise it is skipped (with other luck the order may already have arrived).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from hgwm.datagen.customers import ship_finished
from hgwm.datagen.make import produce_lines
from hgwm.datagen.policy_rules import PolicyRule
from hgwm.datagen.policy_run import BaseRun, SopFields, _in_transit
from hgwm.datagen.sop import is_cycle_week
from hgwm.datagen.state import SimContext, SimState, frozen
from hgwm.datagen.supply import _supplier_response, delay_open_orders, receive_arrivals

Decisions = Mapping[int, Mapping[str, dict]]        # week -> sku -> {ordered, plan, expedited_placed, usual_order}


def decisions_of(records: list[dict]) -> Decisions:
    """The decisions in the records of a `run_policy` run."""
    out: dict[int, dict[str, dict]] = {}
    for r in records:
        out.setdefault(int(r["week"]), {})[r["sku"]] = {
            "ordered": int(r["ordered"]), "plan": int(r["plan"]), "expedited_placed": tuple(r["expedited_placed"]),
            "usual_order": float(r["usual_order"])}
    return out


def _expedite(state: SimState, t: int, week: Mapping[str, dict]) -> SimState:
    wanted = {(s, int(w)) for s, d in week.items() for w in d["expedited_placed"]}
    moved = tuple(replace(po, arrival_week=po.arrival_week - 1, expedited=True)
                  if (po.sku, po.week_placed) in wanted and po.arrival_week >= t + 2 else po
                  for po in state.open_pos)
    return replace(state, open_pos=moved)


def _order(state: SimState, t: int, ctx: SimContext, week: Mapping[str, dict]) -> SimState:
    i, new = ctx.tl.index(t), []
    for s in ctx.net.bought:
        qty = week[s]["ordered"]
        if qty <= 0:
            continue
        sup = ctx.net.supplier_of[s]
        quote = int(ctx.exo.quoted_lt[sup][i])
        new.append(_supplier_response(ctx, s, sup, t, i, qty, quote, week[s]["usual_order"]))
    return replace(state, open_pos=state.open_pos + tuple(new))


def fixed_step(state: SimState, t: int, ctx: SimContext, sop: SopFields,
               week: Mapping[str, dict]) -> tuple[SimState, list[dict]]:
    state = delay_open_orders(state, t, ctx)
    state, _, inflow = receive_arrivals(state, t)
    state = _order(_expedite(state, t, week), t, ctx, week)
    state = replace(state, plan_queue=frozen({(p, t): week[p]["plan"] for ps in ctx.net.makes.values() for p in ps}))
    started: dict[str, int] = {}
    for group in ctx.net.line_groups:
        state, outs = produce_lines(state, t, group, ctx)
        started.update({r[2]: r[6] for out in outs for r in out.allocation_rows})
    state, ship = ship_finished(state, t, ctx)
    by_fg = {r[1]: r for r in ship.rows}
    if is_cycle_week(ctx, t):
        state = replace(state, consensus_delta=sop.consensus_delta, overtime=sop.overtime,
                        priority_boost=sop.priority_boost)
    transit = _in_transit(state)
    return state, [{"week": t, "sku": s, "on_hand": float(state.on_hand[s]), "backlog": float(state.backlog(s)),
                    "started": float(started.get(s, 0)), "receipts": float(inflow.get(s, 0)),
                    "in_transit": transit.get(s, 0.0), "ordered": float(week[s]["ordered"]),
                    "shipped": float(by_fg[s][3]) if s in by_fg else 0.0,
                    "shortfall": float(by_fg[s][5]) if s in by_fg else 0.0,
                    "cancelled": float(by_fg[s][8]) if s in by_fg else 0.0} for s in ctx.net.skus]


def run_fixed(ctx: SimContext, start: SimState, t0: int, horizon: int, rule: PolicyRule, base: BaseRun,
              decisions: Decisions) -> list[dict]:
    """Item-week records of weeks t0+1 .. t0+horizon with the given decisions (`rule`: the policy that
    made them; only its rationing rule still acts)."""
    pctx = replace(ctx, policy=replace(rule, anchor_week=t0 + 1))
    state, rows = start, []
    for t in range(t0 + 1, t0 + horizon + 1):
        state, week = fixed_step(state, t, pctx, base.sop[t], decisions[t])
        rows += week
    return rows
