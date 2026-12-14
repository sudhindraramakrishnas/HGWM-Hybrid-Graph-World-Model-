"""Outbound: ship finished goods; unmet demand becomes backlog with a seasonal fate.

Each week's shortfall becomes a backlog lot whose disposition is drawn from the
configured mix for that SKU and fiscal quarter:
  on_time  ships as soon as stock allows (from next week)
  lump     deferred: the customer takes one consolidated delivery at a quarter end
  cancel   ships if stock allows within `patience_weeks`, otherwise cancelled (lost sale);
           patience 0 = the customer walks away at once (buys elsewhere)
Due backlog ships oldest first, before the current week's demand.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

from hgwm.datagen.state import BacklogLot, ConservationError, SimContext, SimState, add_counts

_QUARTERS = ("Q1", "Q2", "Q3", "Q4")


@dataclass(frozen=True)
class ShipOutcome:
    shipped: dict[str, int]
    short_skus: frozenset[str]           # SKUs with new unmet demand this week
    rows: tuple[tuple, ...]              # tx_backlog rows


def ship_finished(state: SimState, t: int, ctx: SimContext) -> tuple[SimState, ShipOutcome]:
    i = ctx.tl.index(t)
    lots = list(state.backlog_lots)
    on_hand = dict(state.on_hand)
    shipped, rows, short = {}, [], set()
    memory = ctx.cfg.demand.customer_memory
    recent = dict(state.recent_short)
    for p in ctx.net.finished:
        opening = sum(lot.qty for lot in lots if lot.sku == p)
        demand = int(ctx.exo.demand[p][i])
        released = sum(lot.qty for lot in lots if lot.sku == p and lot.disposition == "lump" and lot.due_week == t)
        lots, from_backlog = _ship_due(lots, p, t, on_hand)
        current = min(on_hand[p], demand)
        on_hand[p] -= current
        shortfall = demand - current
        disposition = ""
        if shortfall > 0:
            disposition = _disposition(ctx, p, i, recent.get(p, ()))
            lots.append(_new_lot(ctx, p, t, i, shortfall, disposition))
            if shortfall >= ctx.cfg.inventory.overreaction.min_short_share * max(demand, 1):
                short.add(p)
        lots, cancelled = _cancel_expired(lots, p, t)
        shipped[p] = from_backlog + current
        closing_due = sum(lot.qty for lot in lots if lot.sku == p and lot.due_week <= t + 1)
        closing = sum(lot.qty for lot in lots if lot.sku == p)
        if opening + demand - shipped[p] - cancelled != closing:
            raise ConservationError(f"week {t} sku {p}: backlog {opening} + demand {demand} - shipped "
                                    f"{shipped[p]} - cancelled {cancelled} != {closing}")
        rows.append((t, p, demand, shipped[p], from_backlog, shortfall, disposition, released,
                     cancelled, closing_due, closing - closing_due, closing))
        if memory is not None:
            recent[p] = (recent.get(p, ()) + (int(shortfall > 0),))[-memory.weeks:]
    new_state = replace(state, on_hand=add_counts(state.on_hand, shipped, sign=-1),
                        backlog_lots=tuple(lots), recent_short=MappingProxyType(recent))
    return new_state, ShipOutcome(shipped=shipped, short_skus=frozenset(short), rows=tuple(rows))


def _ship_due(lots: list[BacklogLot], sku: str, t: int, on_hand: dict[str, int]):
    """Ship due backlog oldest first; returns (remaining lots, units shipped)."""
    out, shipped = [], 0
    for lot in sorted(lots, key=lambda x: (x.created_week, x.due_week)):
        if lot.sku == sku and lot.due_week <= t and on_hand[sku] > 0:
            take = min(on_hand[sku], lot.qty)
            on_hand[sku] -= take
            shipped += take
            if lot.qty > take:
                out.append(replace(lot, qty=lot.qty - take))
        else:
            out.append(lot)
    return out, shipped


def _cancel_expired(lots: list[BacklogLot], sku: str, t: int):
    keep, cancelled = [], 0
    for lot in lots:
        if lot.sku == sku and lot.cancel_week is not None and lot.cancel_week <= t:
            cancelled += lot.qty
        else:
            keep.append(lot)
    return keep, cancelled


def _disposition(ctx: SimContext, sku: str, i: int, recent: tuple[int, ...] = ()) -> str:
    quarter = _QUARTERS[int(ctx.quarter[i]) - 1]
    m = ctx.cfg.demand.backlog[sku].mix[quarter]
    on_time, lump, cancel = _remembered_mix(ctx, m.on_time, m.lump, m.cancel, recent)
    u = float(ctx.exo.disposition_u[sku][i])
    if u < on_time:
        return "on_time"
    return "lump" if u < on_time + lump else "cancel"


def _remembered_mix(ctx: SimContext, on_time: float, lump: float, cancel: float,
                    recent: tuple[int, ...]) -> tuple[float, float, float]:
    """Data v3.1 (H4): cancel x (1 + gain x share of recent short weeks), taken from waits, then lump."""
    memory = ctx.cfg.demand.customer_memory
    if memory is None or not recent:
        return on_time, lump, cancel
    extra = min(cancel * memory.cancel_gain * sum(recent) / memory.weeks, on_time + lump)
    from_wait = min(extra, on_time)
    return on_time - from_wait, lump - (extra - from_wait), cancel + extra


def _new_lot(ctx: SimContext, sku: str, t: int, i: int, qty: int, disposition: str) -> BacklogLot:
    if disposition == "lump":
        return BacklogLot(sku, t, qty, "lump", int(ctx.lump_due[i]), None)
    patience = ctx.cfg.demand.backlog[sku].patience_weeks
    cancel_week = t + patience if disposition == "cancel" else None
    return BacklogLot(sku, t, qty, disposition, t + 1, cancel_week)
