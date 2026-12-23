"""Backlog diagnosis: a world model's operators with chosen parts replaced by the generator's own rule.

Path b of the rollout uses the generator context ctxs[b] (new luck, hgwm.policy.luck_floor), so a run
with every part swapped is the generator with that luck, and swapping one part at a time shows how
much of an error that operator makes. Parts:
  alloc   share of each plan granted when capacity or materials are short
  make    units started (allocation and line efficiency together)
  yield   good share of the units started
  lots    extra weeks a made part takes on an overloaded or worn line (the models assume none)
  delay   weeks until a purchase order arrives
  fill    share of a purchase order delivered
"""
from __future__ import annotations

from dataclasses import replace

import torch

from hgwm.datagen.customers import _disposition
from hgwm.datagen.make import produce_lines
from hgwm.datagen.state import SimContext, SimState, frozen
from hgwm.datagen.supply import _supplier_response
from hgwm.transition.backlog import FATES
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.state import WMState
from hgwm.transition.week_operators import _bn

PARTS = ("alloc", "make", "yield", "lots", "delay", "fill")


class TruthSwap:
    """Week operators: `inner` with `parts` from the generator. `usual(b)`: path b's usual order sizes."""

    def __init__(self, inner, parts, ctxs: list[SimContext], start: SimState, base, t0: int, net, usual):
        if set(parts) - set(PARTS):
            raise ValueError(f"unknown parts {sorted(set(parts) - set(PARTS))}")
        self.inner, self.parts, self.ctxs, self.start = inner, frozenset(parts), ctxs, start
        self.base, self.t0, self.net, self.usual = base, t0, net, usual
        self.wear = [start.line_wear] * len(ctxs)
        self.idx = {s: i for i, s in enumerate(net.skus)}
        self.made = torch.nonzero(net.is_make).flatten().tolist()

    def _produce(self, b: int, k: int, on_hand, plan) -> dict[str, dict]:
        """The generator's production week on path b's stock: item -> plan, alloc, started, extra weeks."""
        ctx, start = self.ctxs[b], self.start
        sop = self.base.sop[k - 1] if k - 1 > self.t0 else start
        state = replace(start, on_hand=frozen({s: int(on_hand[i] + 1e-6) for s, i in self.idx.items()}),
                        plan_queue=frozen({(self.net.skus[m], k): int(round(float(plan[m]))) for m in self.made}),
                        wip=(), open_pos=(), backlog_lots=(), overtime=sop.overtime,
                        priority_boost=sop.priority_boost, line_wear=self.wear[b])
        out = {}
        for group in ctx.net.line_groups:
            state, outs = produce_lines(state, k, group, ctx)
            for o in outs:
                for _, _, p, q, a, _, n in o.allocation_rows:
                    out[p] = {"plan": q, "alloc": a, "started": n, "lead": None}
                for _, p, *_, arrival in o.order_rows:
                    out[p]["lead"] = arrival - k
        self.wear[b] = state.line_wear
        return out

    def __call__(self, state, actions, exo, available):
        if not self.parts:
            return self.inner(state, actions, exo, available)
        k, n = state.week + 1, self.net.n
        plan, ordered = _bn(actions.plan, state.batch, 1), _bn(actions.ordered, state.batch, 1)
        i = self.ctxs[0].tl.index(k)
        made = [self._produce(b, k, available[b].tolist(), plan[b]) for b in range(len(self.ctxs))] \
            if self.parts & {"alloc", "make", "lots"} else None
        if "alloc" in self.parts and "make" not in self.parts:
            granted = torch.tensor([[m[self.net.skus[j]]["alloc"] / max(m[self.net.skus[j]]["plan"], 1)
                                     if m[self.net.skus[j]]["plan"] else 1.0 for j in self.made] for m in made],
                                   dtype=DTYPE)
            actions = replace(actions, granted=granted)
        out = self.inner(state, actions, exo, available)
        started, y, wip = out.started.clone(), out.yield_frac.clone(), out.wip_lead.clone()
        fill, lead = out.fill.clone(), out.order_lead.clone()
        for b, ctx in enumerate(self.ctxs):
            for j in self.made:
                s = self.net.skus[j]
                if "make" in self.parts:
                    started[b, j] = made[b][s]["started"]
                if "yield" in self.parts:
                    y[b, j] = float(ctx.exo.yield_[s][i])
                if "lots" in self.parts and made[b][s]["lead"] is not None:
                    wip[b, j] = made[b][s]["lead"]
            if not self.parts & {"delay", "fill"}:
                continue
            for j in torch.nonzero((ordered[b] > 0) & ~self.net.is_make).flatten().tolist():
                s, qty = self.net.skus[j], int(ordered[b, j])
                sup = ctx.net.supplier_of[s]
                po = _supplier_response(ctx, s, sup, k, i, qty, int(ctx.exo.quoted_lt[sup][i]), self.usual(b, k)[s])
                if "delay" in self.parts:
                    lead[b, j] = max(po.arrival_week - k, 1)
                if "fill" in self.parts:
                    fill[b, j] = po.qty_to_receive / qty
        assert started.shape[-1] == n
        return replace(out, started=started, yield_frac=y, yield_feature=y, wip_lead=wip, fill=fill, order_lead=lead)


def swap_open(state: RolloutState, starts: list[SimState], net, orders: bool, lots: bool) -> RolloutState:
    """Path b's open purchase orders (`orders`) and lots in process (`lots`) take the true arrival week
    and quantity they have in the generator state starts[b]."""
    book, w = state.book, state.week
    arrival, delivered = book.arrival.clone(), book.delivered.clone()
    idx = {s: i for i, s in enumerate(net.skus)}
    for b, st in enumerate(starts):
        rows = [(p.sku, p.week_placed, p.arrival_week, p.qty_to_receive) for p in st.open_pos] if orders else []
        rows += [(x.sku, x.start_week, x.arrival_week, x.qty) for x in st.wip] if lots else []
        for s, placed, a, q in rows:
            j = placed - book.base_week
            if not bool(book.exists[b, idx[s], j]):
                raise ValueError(f"{s} placed in week {placed} is not in the order book")
            arrival[b, idx[s], j], delivered[b, idx[s], j] = a, q
    new = type(book)(book.base_week, book.qty, delivered, book.promised, arrival, book.exists)
    return replace(state, book=new, wm=WMState(state.wm.on_hand, new.physical(w, state.wm.horizon), state.wm.backlog))


def rule_fates(ctxs: list[SimContext], net, k: int, recent: list[dict]) -> torch.Tensor:
    """[B, F, 3] what customers do with a shortfall in week k (generator's rule, path b's luck)."""
    i = ctxs[0].tl.index(k)
    out = torch.zeros(len(ctxs), len(net.finished), len(FATES), dtype=DTYPE)
    for b, ctx in enumerate(ctxs):
        for f, s in enumerate(net.finished):
            out[b, f, FATES.index(_disposition(ctx, s, i, recent[b].get(s, ())))] = 1.0
    return out
