"""Run the weekly simulation for one seed and collect the transaction logs.

Week order: safety-stock review -> arrivals -> expedites -> production (frozen plans,
assembly first) -> purchase orders -> shipping & backlog -> over-reaction ->
monthly S&OP (last week of a month) -> plan future production -> publish the supply
plan of record (13-week projection). Every SKU-week is checked for stock conservation
(opening + receipts + produced - consumed - shipped == closing >= 0) and every
SKU's backlog for conservation; a violation raises ConservationError.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from dataclasses import dataclass
from typing import Mapping

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.config import GeneratorConfig
from hgwm.datagen.customers import ship_finished
from hgwm.datagen.decisions import decision_features
from hgwm.datagen.exogenous import Exogenous
from hgwm.datagen.make import produce_lines
from hgwm.datagen.planning import (
    plan_line, protection_weeks, requirement, review_safety_stock, round_up, safety_stock, start_boost,
)
from hgwm.datagen.state import (
    ConservationError, PurchaseOrder, SimContext, SimState, WipLot, build_network, frozen,
    lump_due_weeks,
)
from hgwm.datagen.por import demand_plan, project_supply
from hgwm.datagen.sop import is_cycle_week, run_sop
from hgwm.datagen.supply import delay_open_orders, expedite_orders, place_orders, receive_arrivals

__all__ = ["ConservationError", "SimResult", "make_context", "run", "step"]


@dataclass(frozen=True)
class SimResult:
    logs: Mapping[str, list[tuple]]
    initial_safety_stock: Mapping[str, int]


def make_context(cfg: GeneratorConfig, tl: Timeline, exo: Exogenous, trace=None) -> SimContext:
    pos = tl.fiscal_positions()
    month = pos.month_offset
    month_end = np.append(month[1:] != month[:-1], True)
    return SimContext(cfg=cfg, tl=tl, exo=exo, net=build_network(cfg),
                      lump_due=lump_due_weeks(tl), quarter=pos.quarter, month_end=month_end, trace=trace)


def run(ctx: SimContext) -> SimResult:
    state = initial_state(ctx)
    logs: dict[str, list[tuple]] = defaultdict(list)
    ss_week1: Mapping[str, int] = {}
    for t in (int(x) for x in ctx.tl.ts):
        if t == 1:
            logs["purchase_orders"].extend(_opening_orders(state))
            logs["production"].extend(_opening_wip(state, ctx))
            logs["production_orders"].extend(_opening_wip_orders(state, ctx))
            logs["backlog_opening"].extend(_opening_backlog(state))
        state, week_logs = step(state, t, ctx)
        if t == 1:
            ss_week1 = {s: safety_stock(state, s, 1, ctx) for s in ctx.net.skus}
        if t >= 1:
            for table, rows in week_logs.items():
                logs[table].extend(rows)
    return SimResult(logs=dict(logs), initial_safety_stock=ss_week1)


def step(state: SimState, t: int, ctx: SimContext,
         decisions: list | None = None) -> tuple[SimState, dict[str, list[tuple]]]:
    """One week. `decisions` (E2, optional): receives what the order step looked at (no effect on the run)."""
    opening = state.on_hand
    logs: dict[str, list[tuple]] = defaultdict(list)
    state = delay_open_orders(state, t, ctx)          # what-if delivery delays (no-op without them)
    state = review_safety_stock(state, t, ctx)
    state, receipts, inflow = receive_arrivals(state, t)
    state, logs["expedites"] = expedite_orders(state, t, ctx)
    consumed: dict[str, int] = {}
    produced: dict[str, int] = {}
    limited: set[str] = set()
    for group in ctx.net.line_groups:               # assembly lines, then parts lines
        state, outs = produce_lines(state, t, group, ctx)
        for out in outs:
            for k, v in out.consumed.items():
                consumed[k] = consumed.get(k, 0) + v
            produced.update(out.produced)
            limited |= out.limited_by
            logs["production"].extend(out.production_rows)
            logs["yield"].extend(out.yield_rows)
            logs["allocation"].extend(out.allocation_rows)
            logs["production_orders"].extend(out.order_rows)
            logs["capacity"].append(out.capacity_row)
    if decisions is not None:
        decided_on = state
    state, po_rows = place_orders(state, t, ctx)
    state, ship = ship_finished(state, t, ctx)
    if decisions is not None:
        ordered = {r[1]: r[3] for r in po_rows}
        done = {r[1] for r in logs["expedites"]}
        decisions += [{"week": t, "sku": s, **f}
                      for s, f in decision_features(decided_on, t, ctx, ordered, done).items()]
    state = start_boost(state, ship.short_skus | limited, t, ctx)
    if is_cycle_week(ctx, t):                       # monthly S&OP, before this week's planning
        state, sop = run_sop(state, t, ctx)
        logs["sop_cycles"].extend(sop.cycles)
        logs["sop_decisions"].extend(sop.decisions)
        logs["consensus"].extend(sop.consensus)
        logs["expedites"].extend(sop.expedites)
    for line in ctx.net.line_order:
        state = plan_line(state, t, line, ctx)
    por = project_supply(state, t, ctx, demand_plan(ctx, t, state), ctx.cfg.planning.por_horizon_weeks)
    logs["supply_plan"], logs["supply_plan_lines"] = por.rows()

    logs["ledger"] = _ledger(t, opening, state.on_hand, inflow, produced, consumed, ship.shipped)
    logs["receipts"] = receipts
    logs["purchase_orders"].extend(po_rows)
    logs["backlog"] = list(ship.rows)
    logs.update(_observations(state, t, ctx))
    return state, logs


def initial_state(ctx: SimContext) -> SimState:
    """Steady start: stock at safety stock + one week, pipelines and plans filled."""
    inv, net, ops = ctx.cfg.inventory, ctx.net, ctx.cfg.operations
    t0 = int(ctx.tl.ts[0])
    req = {s: requirement(ctx, s, -1, 0) for s in net.skus}
    basis = {s: (inv.fallback_cv * req[s], protection_weeks(ctx, s, 0), t0) for s in net.skus}
    ss = {s: int(math.ceil(inv.z * sigma * math.sqrt(weeks))) for s, (sigma, weeks, _) in basis.items()}
    lots, pos, queue = [], [], {}
    for s in net.skus:
        q = int(round(req[s]))
        if s in net.bought:
            lt = int(ctx.exo.quoted_lt[net.supplier_of[s]][0])
            pos += [PurchaseOrder(s, net.supplier_of[s], t0 + k - lt, q, q, t0 + k, t0 + k)
                    for k in range(lt)]
        else:
            frozen_wk = ops.frozen_weeks[net.line_of[s]]
            queue.update({(s, t0 + k): round_up(q, ops.batches[s]) for k in range(frozen_wk)})
            if s not in net.finished:
                lots += [WipLot(s, t0 + k - net.lead_eff[s], q, q, 1.0, t0 + k, t0 + k)
                         for k in range(net.lead_eff[s])]
    return SimState(
        on_hand=frozen({s: ss[s] + int(round(req[s])) for s in net.skus}),
        open_pos=tuple(pos), wip=tuple(lots), backlog_lots=(),
        ss_base=frozen(ss), boost_until=frozen({}), plan_queue=frozen(queue), ss_basis=frozen(basis),
    )


# --------------------------------------------------------------------------- helpers

def _ledger(t, opening, closing, inflow, produced, consumed, shipped) -> list[tuple]:
    rows = []
    for s in sorted(closing):
        r, p, c, sh = inflow.get(s, 0), produced.get(s, 0), consumed.get(s, 0), shipped.get(s, 0)
        expected = opening[s] + r + p - c - sh
        if expected != closing[s] or closing[s] < 0:
            raise ConservationError(f"week {t} sku {s}: opening {opening[s]} + receipts {r} + "
                                    f"produced {p} - consumed {c} - shipped {sh} = {expected}, "
                                    f"closing {closing[s]}")
        rows.append((t, s, opening[s], r, p, c, sh, closing[s]))
    return rows


def _observations(state: SimState, t: int, ctx: SimContext) -> dict[str, list[tuple]]:
    i = ctx.tl.index(t)
    net, skus = ctx.net, ctx.cfg.network.skus
    fc = ctx.exo.forecasts.lag1
    in_transit = {s: sum(po.qty_ordered for po in state.open_pos if po.sku == s)
                  + sum(lot.qty for lot in state.wip if lot.sku == s) for s in net.skus}
    backlog = {s: state.backlog(s) for s in net.skus}
    ss = {s: safety_stock(state, s, t, ctx) for s in net.skus}
    node_week = []
    for s in net.skus:
        spec = skus[s]
        f = int(fc[s][i]) if s in net.finished else ""
        d = int(ctx.exo.demand[s][i]) if s in net.finished else ""
        node_week.append((t, f"ns_{s}", spec.type, spec.stage, state.on_hand[s], backlog[s],
                          in_transit[s], f, d, ss[s], spec.lead_time_wk, spec.unit_cost))
    return {
        "demand": [(t, p, int(fc[p][i]), int(ctx.exo.demand[p][i])) for p in net.finished],
        "inventory": [(t, s, state.on_hand[s], backlog[s]) for s in net.skus],
        "pipeline": [(t, s, in_transit[s]) for s in net.skus],
        "node_week": node_week,
        "safety_stock": _safety_stock_rows(state, t, ss, ctx),
    }


def _safety_stock_rows(state: SimState, t: int, ss: dict[str, int], ctx: SimContext) -> list[tuple]:
    """How each week's safety stock was set: z x sigma x sqrt(protection weeks), then any boost."""
    z = ctx.cfg.inventory.z
    rows = []
    for s in ctx.net.skus:
        sigma, weeks, review = state.ss_basis[s]
        until = state.boost_until.get(s)
        active = until is not None and t <= until
        rows.append((t, s, round(sigma, 2), weeks, z, state.ss_base[s],
                     ctx.cfg.inventory.overreaction.boost if active else 0.0, ss[s], review,
                     until if active else ""))
    return rows


def _opening_orders(state: SimState) -> list[tuple]:
    """Orders placed before week 1 and still open: part of the opening position."""
    return [(po.week_placed, po.sku, po.supplier, po.qty_ordered, po.promised_week, po.po_id)
            for po in state.open_pos]


def _opening_wip(state: SimState, ctx: SimContext) -> list[tuple]:
    return [(lot.start_week, lot.sku, ctx.net.line_of[lot.sku], lot.plan, lot.qty, lot.yield_)
            for lot in state.wip]


def _opening_wip_orders(state: SimState, ctx: SimContext) -> list[tuple]:
    return [(lot.start_week, lot.sku, ctx.net.line_of[lot.sku], lot.plan, lot.qty,
             lot.planned_arrival, lot.arrival_week) for lot in state.wip]


def _opening_backlog(state: SimState) -> list[tuple]:
    """Backlog lots still open at the start of week 1 (created during burn-in)."""
    return [(lot.sku, lot.created_week, lot.qty, lot.disposition, lot.due_week,
             lot.cancel_week) for lot in state.backlog_lots]          # None = never cancelled
