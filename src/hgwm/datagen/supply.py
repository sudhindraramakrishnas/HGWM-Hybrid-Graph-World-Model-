"""Inbound: arrivals, expedites and purchase orders.

Purchasing is (s,S): when the inventory position (on hand + open orders) falls
below s = SS + quoted LT x weekly requirement, order up to s + EOQ, rounded up
to the lot multiple and at least the MOQ. The supplier promises the order at
its CURRENT quote; actual arrival adds lateness (more likely for large orders),
unquoted drift and freight delays, or is occasionally a week early.

A `delivery_delay` event (what-if, Phase 6F.7b) moves every order from its suppliers that would
arrive in the event's weeks to max(arrival, promise) + k: open orders at the start of the first
week (so nothing before it changes), new orders when they are placed.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from hgwm.datagen.planning import eoq, mean_requirement, requirement, round_up, safety_stock
from hgwm.datagen.state import PurchaseOrder, SimContext, SimState, add_counts


def receive_arrivals(state: SimState, t: int) -> tuple[SimState, list[tuple], dict[str, int]]:
    inflow: dict[str, int] = {}
    receipts = []
    for po in state.open_pos:
        if po.arrival_week == t:
            inflow[po.sku] = inflow.get(po.sku, 0) + po.qty_to_receive
            on_time_in_full = int(t <= po.promised_week and po.qty_to_receive >= po.qty_ordered)
            receipts.append((t, po.sku, po.supplier, po.qty_ordered, po.qty_to_receive,
                             po.promised_week, t, on_time_in_full, po.po_id))
    for lot in state.wip:
        if lot.arrival_week == t:
            inflow[lot.sku] = inflow.get(lot.sku, 0) + lot.qty
    new_state = replace(
        state,
        on_hand=add_counts(state.on_hand, inflow),
        open_pos=tuple(po for po in state.open_pos if po.arrival_week != t),
        wip=tuple(lot for lot in state.wip if lot.arrival_week != t),
    )
    return new_state, receipts, inflow


def delayed_arrival(arrival: int, promised: int, supplier: str, delays) -> int:
    """Arrival after the delivery_delay events (k weeks late, never early); unchanged outside them."""
    for e in delays:
        k = round(e.magnitude)
        if k > 0 and supplier in e.targets and e.week_start <= arrival <= e.week_end:
            return max(arrival, promised) + k
    return arrival


def delay_open_orders(state: SimState, t: int, ctx: SimContext) -> SimState:
    """At the start of a delivery_delay window, move the open orders due in it."""
    starting = tuple(e for e in ctx.exo.delivery_delays if e.week_start == t)
    if not starting:
        return state
    moved = tuple(replace(po, arrival_week=delayed_arrival(po.arrival_week, po.promised_week, po.supplier, starting))
                  for po in state.open_pos)
    return replace(state, open_pos=moved)


def expedite_orders(state: SimState, t: int, ctx: SimContext) -> tuple[SimState, list[tuple]]:
    spec = ctx.cfg.operations.expedite
    i = ctx.tl.index(t)
    open_pos, rows = state.open_pos, []
    cover_rule = ctx.policy is not None and ctx.policy.expedite_rule == "cover"
    for s in ctx.net.bought:
        weekly = requirement(ctx, s, i - 1, i, state)
        need = spec.lookahead_weeks * weekly
        incoming = sum(po.qty_ordered for po in open_pos if po.sku == s and po.promised_week <= t + 1)
        projected = state.on_hand[s] + incoming - need
        if cover_rule:                       # E1: weeks of cover below the policy's threshold, always acts
            if weekly <= 0 or projected / weekly >= ctx.policy.expedite_cover_weeks:
                continue
        elif projected >= spec.trigger_ss_fraction * safety_stock(state, s, t, ctx):
            continue
        candidates = [po for po in open_pos if po.sku == s and not po.expedited
                      and po.arrival_week >= t + 2]
        if not candidates or (not cover_rule and ctx.exo.po[s].expedite_u[i] >= spec.probability):
            continue
        target = min(candidates, key=lambda po: (po.arrival_week, po.week_placed))
        moved = replace(target, arrival_week=target.arrival_week - 1, expedited=True)
        cost = round(target.qty_ordered * ctx.cfg.network.skus[s].unit_cost * spec.cost_rate
                     + spec.fixed_cost, 2)
        rows.append((t, s, target.supplier, target.promised_week, target.qty_ordered,
                     target.arrival_week, moved.arrival_week, cost, target.po_id, "planner"))
        open_pos = tuple(moved if po is target else po for po in open_pos)
    return replace(state, open_pos=open_pos), rows


def replay_sop_expedites(state: SimState, t: int, ctx: SimContext,
                         skus: Sequence[str]) -> tuple[SimState, list[tuple]]:
    """E1: the logged monthly S&OP expedites, replayed by part at the start of the week after the
    cycle (both simulators; a rollout cannot pull an order into the current week). Each part's
    next open, not yet expedited order arriving in t+2 or later comes one week earlier."""
    spec = ctx.cfg.operations.expedite
    open_pos, rows = state.open_pos, []
    for s in skus:
        candidates = [po for po in open_pos if po.sku == s and not po.expedited and po.arrival_week >= t + 2]
        if not candidates:
            continue
        target = min(candidates, key=lambda po: (po.arrival_week, po.week_placed))
        moved = replace(target, arrival_week=target.arrival_week - 1, expedited=True)
        cost = round(target.qty_ordered * ctx.cfg.network.skus[s].unit_cost * spec.cost_rate + spec.fixed_cost, 2)
        rows.append((t, s, target.supplier, target.promised_week, target.qty_ordered,
                     target.arrival_week, moved.arrival_week, cost, target.po_id, "sop"))
        open_pos = tuple(moved if po is target else po for po in open_pos)
    return replace(state, open_pos=open_pos), rows


def order_quantities(state: SimState, t: int, ctx: SimContext) -> dict[str, tuple[int, int, float]]:
    """(s,S) decisions: sku -> (quantity, quote, usual order size) for the parts to order now."""
    if ctx.policy is not None and not ctx.policy.orders_this_week(t):
        return {}
    i = ctx.tl.index(t)
    out = {}
    for s in ctx.net.bought:
        quote = int(ctx.exo.quoted_lt[ctx.net.supplier_of[s]][i])
        weekly = mean_requirement(ctx, s, i - 1, i, quote, state)
        reorder_point = safety_stock(state, s, t, ctx) + quote * weekly
        position = state.on_hand[s] + sum(po.qty_ordered for po in state.open_pos if po.sku == s)
        if position >= reorder_point:
            continue
        lot = ctx.cfg.operations.lots[s]
        size = eoq(ctx, s, weekly)                       # the policy's order size
        usual = eoq(ctx, s, weekly, scaled=False)        # today's: big orders still run late
        out[s] = (round_up(reorder_point + size - position, lot.multiple, lot.moq), quote, usual)
    return out


def place_orders(state: SimState, t: int, ctx: SimContext,
                 decide_on: SimState | None = None) -> tuple[SimState, list[tuple]]:
    """Place this week's orders. `decide_on` (E1): the view the quantities are decided on
    (default: `state` itself)."""
    i = ctx.tl.index(t)
    new_pos, rows = [], []
    for s, (qty, quote, usual) in order_quantities(decide_on or state, t, ctx).items():
        sup = ctx.net.supplier_of[s]
        po = _supplier_response(ctx, s, sup, t, i, qty, quote, usual)
        new_pos.append(po)
        rows.append((t, s, sup, qty, po.promised_week, po.po_id))
    return replace(state, open_pos=state.open_pos + tuple(new_pos)), rows


def _supplier_response(ctx: SimContext, sku: str, sup: str, t: int, i: int, qty: int,
                       quote: int, usual: float) -> PurchaseOrder:
    beh = ctx.cfg.operations.supplier
    d = ctx.exo.po[sku]
    size_factor = max(1.0, qty / usual) ** beh.load_sensitivity if usual > 0 else 1.0
    otif = float(ctx.exo.otif[sup][i])
    cut = ctx.exo.hidden_otif_cut.get(sup)
    if cut is not None:                          # hidden sub-supplier episode (Phase 6E test C)
        otif = min(otif, float(cut[i]))
    p_miss = min(beh.max_miss_prob, (1 - otif) * size_factor)
    miss = d.miss_u[i] < p_miss
    kind = _pick(beh.miss_kind, d.kind_u[i]) if miss else None
    avail = float(ctx.exo.availability[sup][i])
    received = qty if avail >= 1 else int(qty * avail)
    if kind in ("short", "both"):
        received = int(received * d.short_frac[i])
    delay = int(_pick(beh.late_weeks, d.late_u[i])) if kind in ("late", "both") else 0
    delay += int(ctx.exo.lt_drift[sup][i])
    if ctx.exo.freight_active[i] and d.freight_u[i] < beh.freight_delay_prob:
        delay += 1
    if not miss and delay == 0 and quote >= 2 and d.early_u[i] < beh.early_prob:
        delay = -1
    if ctx.trace is not None:
        ctx.trace("po", {"po_id": PurchaseOrder(sku, sup, t, qty, 0, 0, 0).po_id, "week": t, "sku": sku,
                         "supplier": sup, "qty": qty, "quote": quote, "p_miss": p_miss, "availability": avail,
                         "drift": int(ctx.exo.lt_drift[sup][i]), "freight_active": bool(ctx.exo.freight_active[i])})
    arrival = t + quote + delay
    started = tuple(e for e in ctx.exo.delivery_delays if e.week_start <= t)    # later windows: at their start
    arrival = delayed_arrival(arrival, t + quote, sup, started)
    return PurchaseOrder(sku, sup, t, qty, received, t + quote, arrival)


def _pick(probs: Mapping, u: float):
    """Inverse-CDF pick from a {outcome: probability} mapping."""
    total = sum(probs.values())
    acc = 0.0
    for outcome, p in probs.items():
        acc += p / total
        if u < acc:
            return outcome
    return list(probs)[-1]
