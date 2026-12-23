"""E1 best-possible check: the generator itself, with new luck after the start week.

A model that knew everything the generator knows at the start (true state, demand, the hidden
supplier reliability and sub-supplier episodes) but not the future luck would still miss by this
much. The luck re-drawn after week t0: supplier misses / lateness / short shipments / freight /
early arrivals (purchasing), yields, line efficiency, rationing weights and make-lead-time stretch
(operations), and what customers do with a backlog (customers). Everything up to t0 is unchanged.
Slightly optimistic as a floor: it also knows the future of the hidden supplier conditions.
"""
from __future__ import annotations

from dataclasses import fields, replace
from types import MappingProxyType

import numpy as np

from hgwm.datagen.exogenous import PoDraws, operations_draws, po_draws
from hgwm.datagen.state import SimContext


def _splice(old: np.ndarray, new: np.ndarray, i0: int) -> np.ndarray:
    out = np.array(old, copy=True)
    out[i0:] = new[i0:]
    return out


def _splice_map(old, new, i0: int):
    if set(old) != set(new):
        raise ValueError("re-drawn luck has different items")
    return MappingProxyType({k: _splice(old[k], new[k], i0) for k in old})


def redraw_luck(ctx: SimContext, cfg, t0: int, draw: int, dataset_seed: int) -> SimContext:
    """`ctx` with the luck of weeks after t0 re-drawn (draw number `draw`; reproducible)."""
    ss = np.random.SeedSequence([dataset_seed, t0, draw, 7919])
    r_ops, r_po, r_cust = (np.random.default_rng(s) for s in ss.spawn(3))
    exo, ts, i0 = ctx.exo, ctx.tl.ts, ctx.tl.index(t0 + 1)
    yields, eff, prio, stretch = operations_draws(cfg, ts, r_ops)
    po_new = po_draws(cfg, ts, r_po)
    po = {s: PoDraws(**{f.name: _splice(getattr(exo.po[s], f.name), getattr(po_new[s], f.name), i0)
                        for f in fields(PoDraws)}) for s in exo.po}
    disp = {s: r_cust.random(len(ts)) for s in cfg.network.finished}
    new = replace(exo, yield_=_splice_map(exo.yield_, yields, i0), efficiency=_splice_map(exo.efficiency, eff, i0),
                  priority=_splice_map(exo.priority, prio, i0), stretch_u=_splice_map(exo.stretch_u, stretch, i0),
                  disposition_u=_splice_map(exo.disposition_u, disp, i0), po=MappingProxyType(po))
    return replace(ctx, exo=new)


# --------------------------------------------------------------------------- open orders (fair floor)
# In the generator an order's fate (late, short) is drawn when it is placed. A floor that keeps the
# fate of the orders open at the start knows something no model can; the fair floor re-draws it
# from the same hidden values (traced), keeping only outcomes that arrive after the start.

MAX_TRIES = 1000


def po_trace(cfg, calib, seed: int) -> dict[str, dict]:
    """po_id -> the hidden values behind the order's response (the logged run's own trace)."""
    from hgwm.diagnostics.ceiling import trace_seed
    pos, _ = trace_seed(cfg, calib, seed)
    return {r["po_id"]: r for r in pos}


def _response(rec: dict, ctx: SimContext, rng: np.random.Generator) -> tuple[int, int]:
    """(received, arrival) of one order with new uniforms (mirrors datagen.supply._supplier_response)."""
    from hgwm.datagen.supply import _pick, delayed_arrival
    beh, t, qty, quote = ctx.cfg.operations.supplier, rec["week"], rec["qty"], rec["quote"]
    u = rng.random(6)
    miss = u[0] < rec["p_miss"]
    kind = _pick(beh.miss_kind, u[1]) if miss else None
    received = qty if rec["availability"] >= 1 else int(qty * rec["availability"])
    if kind in ("short", "both"):
        lo, hi = beh.short_fraction
        received = int(received * (lo + (hi - lo) * u[2]))
    delay = int(_pick(beh.late_weeks, u[3])) if kind in ("late", "both") else 0
    delay += rec["drift"]
    if rec["freight_active"] and u[4] < beh.freight_delay_prob:
        delay += 1
    if not miss and delay == 0 and quote >= 2 and u[5] < beh.early_prob:
        delay = -1
    started = tuple(e for e in ctx.exo.delivery_delays if e.week_start <= t)
    return received, delayed_arrival(t + quote + delay, t + quote, rec["supplier"], started)


def refate_open_orders(state, trace: dict[str, dict], t0: int, ctx: SimContext, rng: np.random.Generator):
    """`state` with every order open at t0 given a new fate, drawn until it arrives after t0
    (an expedited order keeps its one week gained). Returns (state, orders re-drawn)."""
    new, n = [], 0
    for po in state.open_pos:
        rec = trace.get(po.po_id)
        if rec is None:
            raise KeyError(f"{po.po_id} is not in the trace")
        if (rec["sku"], rec["week"], rec["qty"]) != (po.sku, po.week_placed, po.qty_ordered):
            raise ValueError(f"trace of {po.po_id} does not match the order")
        for _ in range(MAX_TRIES):
            received, arrival = _response(rec, ctx, rng)
            arrival -= int(po.expedited)
            if arrival > t0:
                break
        else:
            received, arrival = po.qty_to_receive, po.arrival_week      # cannot happen in practice
        new.append(replace(po, qty_to_receive=received, arrival_week=arrival))
        n += 1
    return replace(state, open_pos=tuple(new)), n


# --------------------------------------------------------------------------- realistic floor
# The fair floor still knows each supplier's hidden reliability (the drifting OTIF and sub-supplier
# cuts). The realistic floor replaces it, for the open orders and every week after the start, by
# what a planner could estimate at the start from the goods receipts so far.

HALF_LIFE, WINDOW, PRIOR_WEIGHT = 13.0, 52, 5.0


def _true_otif(ctx: SimContext, sup: str, i: int) -> float:
    otif = float(ctx.exo.otif[sup][i])
    cut = ctx.exo.hidden_otif_cut.get(sup)
    return min(otif, float(cut[i])) if cut is not None else otif


def _size_factor(rec: dict, ctx: SimContext) -> float:
    """The order's size factor, recovered from its traced miss probability."""
    miss = 1.0 - _true_otif(ctx, rec["supplier"], ctx.tl.index(rec["week"]))
    cap = ctx.cfg.operations.supplier.max_miss_prob
    return rec["p_miss"] / miss if miss > 0 and rec["p_miss"] < cap - 1e-12 else 1.0


def _other_cause(rec: dict, beh) -> float:
    """Chance the order misses OTIF for a known reason (drift, freight surge, short availability)."""
    if rec["drift"] > 0 or rec["availability"] < 1:
        return 1.0
    return beh.freight_delay_prob if rec["freight_active"] else 0.0


def estimate_reliability(receipts, trace: dict[str, dict], ctx: SimContext, t0: int) -> dict[str, float]:
    """Supplier -> OTIF a planner could estimate at the close of t0 from goods receipts (weighted by
    recency, half-life 13 weeks), with known causes of lateness taken out and few receipts pulled
    towards the baseline."""
    beh = ctx.cfg.operations.supplier
    base_miss = 1.0 - beh.otif_baseline
    seen = receipts[(receipts["week_received"] <= t0) & (receipts["week_received"] > t0 - WINDOW)]
    out = {}
    for sup in ctx.exo.otif:
        rows = seen[(seen["supplier"] == sup) & seen["po_id"].isin(trace)]
        if rows.empty:
            out[sup] = beh.otif_baseline
            continue
        recs = [trace[p] for p in rows["po_id"]]
        w = 0.5 ** ((t0 - rows["week_received"].to_numpy()) / HALF_LIFE)
        bad = 1.0 - rows["otif_flag"].to_numpy(float)
        q = np.array([_other_cause(r, beh) for r in recs])
        size = np.array([_size_factor(r, ctx) for r in recs])
        q_bar, size_bar = float((w * q).sum() / w.sum()), float((w * size).sum() / w.sum())
        prior = base_miss * size_bar + (1 - base_miss * size_bar) * q_bar
        rate = (float((w * bad).sum()) + PRIOR_WEIGHT * prior) / (float(w.sum()) + PRIOR_WEIGHT)
        p_miss = (rate - q_bar) / (1 - q_bar) if q_bar < 1 else base_miss
        out[sup] = float(np.clip(1.0 - p_miss / max(size_bar, 1e-9), 0.05, 0.999))
    return out


def with_reliability(ctx: SimContext, t0: int, otif: dict[str, float]) -> SimContext:
    """`ctx` with each supplier's hidden reliability after t0 replaced by `otif` (no sub-supplier cuts)."""
    i0 = ctx.tl.index(t0 + 1)
    new_otif = {}
    for s, v in ctx.exo.otif.items():
        a = np.array(v, copy=True)
        a[i0:] = otif.get(s, a[i0 - 1])
        new_otif[s] = a
    cuts = {}
    for s, v in ctx.exo.hidden_otif_cut.items():
        a = np.array(v, copy=True)
        a[i0:] = 1.0
        cuts[s] = a
    return replace(ctx, exo=replace(ctx.exo, otif=MappingProxyType(new_otif),
                                    hidden_otif_cut=MappingProxyType(cuts)))


def estimated_trace(trace: dict[str, dict], state, ctx: SimContext, otif: dict[str, float]) -> dict[str, dict]:
    """The open orders' traced values with the miss probability from the estimated reliability."""
    cap = ctx.cfg.operations.supplier.max_miss_prob
    out = dict(trace)
    for po in state.open_pos:
        rec = trace[po.po_id]
        p = min(cap, (1.0 - otif[rec["supplier"]]) * _size_factor(rec, ctx))
        out[po.po_id] = {**rec, "p_miss": p}
    return out
