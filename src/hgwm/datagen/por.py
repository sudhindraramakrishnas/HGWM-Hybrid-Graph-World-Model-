"""Supply plan of record (POR): the planners' 13-week view of supply, published every week.

A read-only projection from what planners know at the end of week t:
  requirement       pumps: the demand plan (S&OP consensus = forecast + agreed adjustment);
                    parts: parents' planned starts x qty-per (MRP)
  planned_start     made SKUs: firm inside the frozen window (the plan queue), beyond it
                    whole batches to reach safety stock, capped at the capacity planners
                    expect (announced stoppages, S&OP overtime)
  planned_receipts  finished output, WIP completions at their planned week, open purchase
                    orders at their promised week (as ordered), planned (s,S) orders
  projected_balance on hand - backlog + receipts - requirement, week by week (negative =
                    projected shortfall)
The POR never changes the simulation; execution then differs (rationing, throughput,
yield, late suppliers), which is what plan-vs-actual measures. Planned receipts of made
items ignore yield, exactly as the production planners do.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from hgwm.datagen.planning import eoq, known_capacity, round_up, safety_stock
from hgwm.datagen.state import SimContext, SimState

DemandPlan = Callable[[str, int], float]      # (finished sku, target week) -> units


@dataclass(frozen=True)
class SupplyPlan:
    made_week: int
    weeks: tuple[int, ...]
    requirement: Mapping[str, np.ndarray]
    planned_start: Mapping[str, np.ndarray]
    planned_receipts: Mapping[str, np.ndarray]
    firm_receipts: Mapping[str, np.ndarray]
    balance: Mapping[str, np.ndarray]
    line_load: Mapping[str, np.ndarray]
    line_capacity: Mapping[str, np.ndarray]
    unmet_load: Mapping[str, np.ndarray]       # planned need the expected capacity could not take

    def shortfall(self, sku: str, weeks: int | None = None) -> float:
        """Largest projected deficit (units) within the first `weeks` weeks."""
        bal = self.balance[sku][:weeks]
        return float(max(0.0, -bal.min())) if len(bal) else 0.0

    def rows(self) -> tuple[list[tuple], list[tuple]]:
        sku_rows, line_rows = [], []
        for k, w in enumerate(self.weeks):
            for s in self.requirement:
                sku_rows.append((self.made_week, w, k + 1, s, _r(self.requirement[s][k]),
                                 _r(self.planned_start[s][k]), _r(self.planned_receipts[s][k]),
                                 _r(self.firm_receipts[s][k]), _r(self.balance[s][k])))
            for line in self.line_load:
                line_rows.append((self.made_week, w, k + 1, line, _r(self.line_load[line][k]),
                                  _r(self.line_capacity[line][k]), _r(self.unmet_load[line][k])))
        return sku_rows, line_rows


def _r(x: float) -> float:
    return round(float(x), 2)


def demand_plan(ctx: SimContext, t: int, state: SimState | None) -> DemandPlan:
    """Forecast made at t, plus the S&OP adjustment in force (None = unconstrained)."""
    i = ctx.tl.index(t)
    last = len(ctx.tl.ts) - 1

    def plan(sku: str, week: int) -> float:
        fc = ctx.exo.forecasts.ahead(sku, i, min(ctx.tl.index(week), last))
        if state is None:
            return float(fc)
        return max(0.0, float(fc) + state.consensus_delta.get((sku, week), 0.0))
    return plan


def project_supply(state: SimState, t: int, ctx: SimContext, demand: DemandPlan, horizon: int) -> SupplyPlan:
    net = ctx.net
    ext = horizon + max(net.lead_eff.values()) + 1          # look further so late weeks are planned
    weeks = list(range(t + 1, t + 1 + ext))
    p = _Projection(state, t, ctx, weeks)
    for fg in net.finished:
        p.req[fg] = np.array([demand(fg, w) for w in weeks])
    for line in net.line_order:                              # assembly first, then parts lines
        for sku in net.makes[line]:
            if sku not in net.finished:
                p.req[sku] = p.dependent_requirement(sku)
        p.plan_line(line)
    for sku in net.bought:
        p.req[sku] = p.dependent_requirement(sku)
        p.plan_purchases(sku)
    cut = slice(0, horizon)
    crop = lambda d: {k: v[cut].copy() for k, v in d.items()}   # noqa: E731
    return SupplyPlan(t, tuple(weeks[cut]), crop(p.req), crop(p.start), crop(p.rec), crop(p.firm),
                      crop(p.balance()), crop(p.load), crop(p.cap), crop(p.unmet))


class _Projection:
    def __init__(self, state: SimState, t: int, ctx: SimContext, weeks: list[int]) -> None:
        self.state, self.t, self.ctx, self.weeks = state, t, ctx, weeks
        n, skus = len(weeks), ctx.net.skus
        zeros = lambda: np.zeros(n)   # noqa: E731
        self.req = {s: zeros() for s in skus}
        self.start = {s: zeros() for s in skus}
        self.rec = {s: zeros() for s in skus}
        self.firm = {s: zeros() for s in skus}
        self.load = {line: zeros() for line in ctx.net.makes}
        self.cap = {line: zeros() for line in ctx.net.makes}
        self.unmet = {line: zeros() for line in ctx.net.makes}
        self.opening = {s: float(state.on_hand[s] - state.backlog(s)) for s in skus}
        self.ss = {s: float(safety_stock(state, s, t, ctx)) for s in skus}
        self._known_arrivals()

    def _idx(self, week: int) -> int | None:
        k = max(week, self.t + 1) - (self.t + 1)             # overdue = expected next week
        return k if k < len(self.weeks) else None

    def _known_arrivals(self) -> None:
        for lot in self.state.wip:                           # planners see the planned completion
            k = self._idx(lot.planned_arrival)
            if k is not None:
                self.rec[lot.sku][k] += lot.qty
                self.firm[lot.sku][k] += lot.qty
        for po in self.state.open_pos:                       # planners see the promise and the qty ordered
            k = self._idx(po.promised_week)
            if k is not None:
                self.rec[po.sku][k] += po.qty_ordered
                self.firm[po.sku][k] += po.qty_ordered

    def dependent_requirement(self, sku: str) -> np.ndarray:
        return sum((qty * self.start[parent] for parent, qty in self.ctx.net.parents.get(sku, ())),
                   np.zeros(len(self.weeks)))

    def balance(self) -> dict[str, np.ndarray]:
        return {s: self.opening[s] + np.cumsum(self.rec[s] - self.req[s]) for s in self.rec}

    def _projected_after(self, sku: str, k: int) -> float:
        return self.opening[sku] + float(np.sum(self.rec[sku][:k + 1] - self.req[sku][:k + 1]))

    def plan_line(self, line: str) -> None:
        ctx, ops = self.ctx, self.ctx.cfg.operations
        products = ctx.net.makes[line]
        lead = {p: 0 if p in ctx.net.finished else ctx.net.lead_eff[p] for p in products}
        for k, week in enumerate(self.weeks):
            firm, want = {}, {}
            for p in products:
                queued = self.state.plan_queue.get((p, week))
                if queued is not None:
                    firm[p] = float(queued)
                    continue
                a = k + lead[p]
                if a >= len(self.weeks):
                    want[p] = 0.0
                    continue
                want[p] = float(round_up(self.ss[p] - self._projected_after(p, a), ops.batches[p]))
            capacity = float(known_capacity(ctx, line, self.t, week, self.state))
            free = max(0.0, capacity - sum(firm.values()))
            total = sum(want.values())
            scale = min(1.0, free / total) if total > 0 else 1.0
            got = {p: float(int(q * scale) // ops.batches[p] * ops.batches[p]) if scale < 1 else q
                   for p, q in want.items()}
            self.unmet[line][k] = total - sum(got.values())
            for p, q in {**firm, **got}.items():
                self.start[p][k] = q
                a = k + lead[p]
                if a < len(self.weeks):
                    self.rec[p][a] += q
                    if p in firm:
                        self.firm[p][a] += q
            self.load[line][k] = sum(firm.values()) + sum(got.values())
            self.cap[line][k] = capacity

    def plan_purchases(self, sku: str) -> None:
        """Planned (s,S) orders, as the purchasing rule would place them in later weeks."""
        ctx = self.ctx
        supplier = ctx.net.supplier_of[sku]
        quote = int(ctx.exo.quoted_lt[supplier][ctx.tl.index(self.t)])
        lot = ctx.cfg.operations.lots[sku]
        req = self.req[sku]
        on_order = sum(po.qty_ordered for po in self.state.open_pos if po.sku == sku)
        stock = self.opening[sku]
        for k in range(len(self.weeks)):
            weekly = float(np.mean(req[k:k + max(1, quote)])) if k < len(req) else 0.0
            reorder_point = self.ss[sku] + quote * weekly
            position = stock + on_order
            if position < reorder_point:
                qty = round_up(reorder_point + eoq(ctx, sku, weekly) - position, lot.multiple, lot.moq)
                on_order += qty
                if k + quote < len(self.weeks):
                    self.rec[sku][k + quote] += qty
            arriving = self.rec[sku][k]
            on_order -= arriving
            stock += arriving - req[k]
