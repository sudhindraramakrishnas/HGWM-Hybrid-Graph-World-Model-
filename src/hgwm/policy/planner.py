"""E1: the policy's planner on the world model's predicted state.

The generator's planning functions (hgwm.datagen) run unchanged on a "shadow" generator state,
one per rollout path, rebuilt each week from that path's predicted state:

  physical part   stock, open purchase orders, component lots and backlog: from the path's
                  RolloutState (what the world model predicted)
  planner memory  frozen production plans, safety stock base and boosts, expedited orders,
                  recent shortages (customer memory), S&OP decisions: carried per path

Each week:
  decide(state, k)   before the week: safety-stock review, expedites, orders (on the projected
                     view, as hgwm.datagen.policy_run), this week's frozen plan, the customers'
                     reaction to a shortfall (the generator's disposition rule and draws) and,
                     for a fixed allocation rule, the share of each plan it grants
  observe(...)       after the week: customer memory, safety-stock boosts, S&OP decisions
                     (copied from the logged run), next plans (plan_line) and the plan of record,
                     whose columns the world model reads for the next week (state overrides)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
import torch
from torch import Tensor

from hgwm.datagen.customers import _disposition
from hgwm.datagen.make import ration_materials
from hgwm.datagen.planning import plan_line, review_safety_stock, safety_stock, start_boost
from hgwm.datagen.policy_rules import allocation_weights
from hgwm.datagen.decisions import decision_features
from hgwm.datagen.policy_run import BaseRun, planned_use_view
from hgwm.datagen.por import demand_plan, project_supply
from hgwm.datagen.sop import is_cycle_week
from hgwm.datagen.state import BacklogLot, PurchaseOrder, SimContext, SimState, WipLot, frozen, priority_factor
from hgwm.datagen.supply import expedite_orders, order_quantities, replay_sop_expedites
from hgwm.encoder.rich_state import POR_LAGS
from hgwm.graph.schema import NS, RES
from hgwm.transition.backlog import FATES
from hgwm.transition.inputs import WeekActions, WeekExogenous
from hgwm.transition.network import WMNetwork
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.state import WeekFlows

ALLOCATION_MODES = ("learned", "rule")


@dataclass(frozen=True)
class _Pending:
    """What decide() learned for one path, used by observe()."""
    limited: frozenset[str]
    ordered: dict[str, int]
    expedites: tuple[tuple[str, float], ...]       # (sku, cost)
    features: dict[str, dict[str, float]]


class ModelPlanner:
    """One policy's planner for B paths of one world-model member."""

    def __init__(self, ctx: SimContext, base: BaseRun, net: WMNetwork, lines: tuple[str, ...],
                 start: SimState, paths: int, allocation_mode: str = "learned", path_offset: int = 0,
                 plan_columns: bool = True):
        """`plan_columns=False`: skip the plan of record (only the world model reads it)."""
        if ctx.policy is None:
            raise ValueError("ModelPlanner needs a policy in the context")
        if set(net.skus) != set(ctx.net.skus):
            raise ValueError("world-model items differ from the generator's")
        if allocation_mode not in ALLOCATION_MODES:
            raise ValueError(f"allocation_mode must be one of {ALLOCATION_MODES}")
        self.ctx, self.base, self.net, self.lines = ctx, base, net, lines
        self.idx = {s: i for i, s in enumerate(net.skus)}
        self.made = torch.nonzero(net.is_make).flatten().tolist()
        self.mode, self.offset, self.plan_columns = allocation_mode, path_offset, plan_columns
        self.use_rule = allocation_mode == "rule" or ctx.policy.allocation_rule != "logged_priority"
        expedited = frozenset((po.sku, po.week_placed) for po in start.open_pos if po.expedited)
        self.memory = [start] * paths
        self.expedited = [expedited] * paths
        self.pending: list[_Pending | None] = [None] * paths
        self.first_week: int | None = None          # the start state already holds that S&OP
        self.records: list[dict] = []
        self.usual: list[dict[str, float]] = [{}] * paths     # this week's usual order sizes (diagnosis)

    # ------------------------------------------------------------------ shadow state
    def _physical(self, state: RolloutState, k: int, arrivals: bool) -> list[dict]:
        """Per path: on hand, open orders, lots and backlog as generator objects."""
        net, ctx = self.net, self.ctx
        on_hand = state.wm.on_hand + (state.wm.pipeline[..., 0] if arrivals else 0)
        on_hand = on_hand.numpy()
        book = state.book
        starts = (torch.arange(book.slots) + book.base_week).numpy()
        ex, qty, dlv = book.exists.numpy(), book.qty.numpy(), book.delivered.numpy()
        prom, arr = book.promised.numpy(), book.arrival.numpy()
        backlog = (state.wm.backlog.on_time + state.wm.backlog.cancel + state.wm.backlog.lump).numpy()
        close = state.week
        out = []
        for b in range(on_hand.shape[0]):
            pos, lots, bl = [], [], []
            for i, j in zip(*np.nonzero(ex[b] & (arr[b] > k))):
                s, start = net.skus[i], int(starts[j])
                if s in ctx.net.bought:
                    pos.append(PurchaseOrder(s, ctx.net.supplier_of[s], start, float(qty[b, i, j]),
                                             float(dlv[b, i, j]), int(prom[b, i, j]), int(arr[b, i, j]),
                                             (s, start) in self.expedited[b]))
                else:
                    lots.append(WipLot(s, start, float(qty[b, i, j]), float(qty[b, i, j]), 1.0,
                                       int(prom[b, i, j]), int(arr[b, i, j])))
            for f, a in zip(*np.nonzero(backlog[b] > 1e-9)):
                bl.append(BacklogLot(net.finished[f], close - int(a), float(backlog[b, f, a]), "on_time",
                                     close + 1, None))
            out.append({"on_hand": frozen({s: float(on_hand[b, i]) for i, s in enumerate(net.skus)}),
                        "open_pos": tuple(pos), "wip": tuple(lots), "backlog_lots": tuple(bl)})
        return out

    def _sim(self, b: int, phys: dict) -> SimState:
        return replace(self.memory[b], **phys)

    # ------------------------------------------------------------------ before the week
    def decide(self, state: RolloutState, k: int, exo: WeekExogenous, capacity: Tensor) -> tuple[WeekActions, Tensor]:
        """Week k's actions per path and the customers' fate split [B, F, 3]."""
        ctx, net = self.ctx, self.net
        i = ctx.tl.index(k)
        phys = self._physical(state, k, arrivals=True)
        n_paths = len(phys)
        plan, ordered = torch.zeros(n_paths, net.n, dtype=DTYPE), torch.zeros(n_paths, net.n, dtype=DTYPE)
        fates = torch.zeros(n_paths, len(net.finished), len(FATES), dtype=DTYPE)
        granted = torch.ones(n_paths, len(self.made), dtype=DTYPE)
        cap = {line: float(capacity[r]) for r, line in enumerate(self.lines)}
        expedites = []
        self.first_week = k if self.first_week is None else self.first_week
        sop_skus = self.base.sop[k - 1].expedite_skus if k > self.first_week else ()
        for b in range(n_paths):
            sim = review_safety_stock(self._sim(b, phys[b]), k, ctx)
            before = {(po.sku, po.week_placed) for po in sim.open_pos if po.expedited}
            sim, exp_rows = expedite_orders(sim, k, ctx)
            if sop_skus:
                sim, sop_rows = replay_sop_expedites(sim, k, ctx, sop_skus)
                exp_rows = exp_rows + sop_rows
            moved = {(po.sku, po.week_placed) for po in sim.open_pos if po.expedited} - before
            expedites += [(self.idx[s], placed, b) for s, placed in sorted(moved)]
            self.expedited[b] = self.expedited[b] | moved
            view = planned_use_view(sim, k, ctx)
            decided = order_quantities(view, k, ctx)
            q = {s: d[0] for s, d in decided.items()}
            self.usual[b] = {s: d[2] for s, d in decided.items()}
            for s, v in q.items():
                ordered[b, self.idx[s]] = float(v)
            week_plan = {p: int(sim.plan_queue.get((p, k), 0)) for line in ctx.net.makes for p in ctx.net.makes[line]}
            for p, v in week_plan.items():
                plan[b, self.idx[p]] = float(v)
            for f, sku in enumerate(net.finished):
                fates[b, f, FATES.index(_disposition(ctx, sku, i, sim.recent_short.get(sku, ())))] = 1.0
            shares, limited = self._ration(sim, k, i, week_plan, cap)
            granted[b] = torch.tensor([shares.get(net.skus[m], 1.0) for m in self.made], dtype=DTYPE)
            queue = {key: v for key, v in sim.plan_queue.items() if key[1] != k}
            self.memory[b] = replace(sim, plan_queue=frozen(queue))
            self.pending[b] = _Pending(frozenset(limited), q, tuple((r[1], float(r[7])) for r in exp_rows),
                                       decision_features(view, k, ctx, q, {r[1] for r in exp_rows}))
        actions = WeekActions(plan, ordered, tuple(expedites), granted if self.use_rule else None)
        return actions, fates

    def _ration(self, sim: SimState, k: int, i: int, plan: dict[str, int], cap: dict[str, float]
                ) -> tuple[dict[str, float], set[str]]:
        """The generator's capacity cut and material rationing under the policy's weights:
        share of each plan granted, and the materials that cut a plan (for safety-stock boosts)."""
        ctx = self.ctx
        avail = dict(sim.on_hand)
        shares, limited = {}, set()
        oldest = {}
        for lot in sim.backlog_lots:
            oldest[lot.sku] = max(oldest.get(lot.sku, 0), k - lot.created_week)
        solar = frozenset(ctx.cfg.groups.get("solar", ()))
        for group in ctx.net.line_groups:
            runnable, weights = {}, {}
            for line in group:
                products = ctx.net.makes[line]
                total = sum(plan[p] for p in products)
                c = cap[line]
                fit = {p: plan[p] if total <= c else int(plan[p] * c / total) for p in products}
                logged = {p: float(ctx.exo.priority[p][i]) * priority_factor(sim, p, k) for p in products}
                weights.update(allocation_weights(ctx.policy.allocation_rule, fit, logged, solar, oldest,
                                                  frozenset(ctx.net.finished)))
                runnable.update(fit)
            alloc, limiting = ration_materials(runnable, {s: int(v) for s, v in avail.items()},
                                               ctx.net.children, weights)
            for p, a in alloc.items():
                shares[p] = a / plan[p] if plan[p] > 0 else 1.0
                for child, qty in ctx.net.children.get(p, ()):
                    avail[child] = avail.get(child, 0) - a * qty
            limited |= {m for m in limiting.values() if m}
        return shares, limited

    # ------------------------------------------------------------------ after the week
    def observe(self, state: RolloutState, flows: WeekFlows, k: int) -> dict[str, dict[str, Tensor]]:
        """Update each path's planner after week k; returns the plan columns for the state (overrides)."""
        ctx, net = self.ctx, self.net
        phys = self._physical(state, k, arrivals=False)
        short = flows.new_backlog.numpy()
        demand = flows.demand.expand_as(flows.new_backlog).numpy()
        memory = ctx.cfg.demand.customer_memory
        min_share = ctx.cfg.inventory.overreaction.min_short_share
        por_h = ctx.cfg.planning.por_horizon_weeks
        cols = _empty_overrides(len(phys), net.n, len(self.lines), self.plan_columns)
        for b in range(len(phys)):
            sim = self._sim(b, phys[b])
            recent = dict(sim.recent_short)
            fg_short = set()
            for f, sku in enumerate(net.finished):
                if memory is not None:
                    recent[sku] = (recent.get(sku, ()) + (int(short[b, f] > 0.5),))[-memory.weeks:]
                if short[b, f] > 0.5 and short[b, f] >= min_share * max(demand[b, f], 1.0):
                    fg_short.add(sku)
            sim = replace(sim, recent_short=MappingProxyType(recent))
            sim = start_boost(sim, fg_short | self.pending[b].limited, k, ctx)
            if is_cycle_week(ctx, k):
                f = self.base.sop[k]
                sim = replace(sim, consensus_delta=f.consensus_delta, overtime=f.overtime,
                              priority_boost=f.priority_boost)
            for line in ctx.net.line_order:
                sim = plan_line(sim, k, line, ctx)
            por = project_supply(sim, k, ctx, demand_plan(ctx, k, sim), por_h) if self.plan_columns else None
            self._fill(cols, b, sim, por, k)
            self.memory[b] = sim
            self._record(b, k, state, flows)
        return {t: MappingProxyType({c: torch.from_numpy(v) for c, v in d.items()}) for t, d in cols.items()}

    def _fill(self, cols, b: int, sim: SimState, por, k: int) -> None:
        ctx = self.ctx
        for s, i in self.idx.items():
            for j in range(1, POR_LAGS + 1 if por is not None else 1):
                cols[NS][f"por_start_l{j}"][b, i] = por.planned_start[s][j - 1]
                cols[NS][f"por_firm_l{j}"][b, i] = por.firm_receipts[s][j - 1]
                cols[NS][f"por_req_l{j}"][b, i] = por.requirement[s][j - 1]
            cols[NS]["safety_stock"][b, i] = safety_stock(sim, s, k, ctx)
            until = sim.boost_until.get(s)
            cols[NS]["ss_boost_left"][b, i] = max(0, until - k) if until is not None and k <= until else 0
        for r, line in enumerate(self.lines if por is not None else ()):
            for j in range(1, POR_LAGS + 1):
                cols[RES][f"plan_cap_l{j}"][b, r] = por.line_capacity[line][j - 1]
                cols[RES][f"plan_load_l{j}"][b, r] = por.line_load[line][j - 1]

    def _record(self, b: int, k: int, state: RolloutState, flows: WeekFlows) -> None:
        net, p = self.net, self.pending[b]
        fin = {s: f for f, s in enumerate(net.finished)}
        on_hand, started = state.wm.on_hand[b], flows.started[b]
        receipts, in_transit = flows.receipts[b], state.wm.pipeline[b].sum(-1)
        backlog = state.wm.backlog.total()[b]
        exp = {}
        for s, cost in p.expedites:
            n, c = exp.get(s, (0, 0.0))
            exp[s] = (n + 1, c + cost)
        for s, i in self.idx.items():
            f = fin.get(s)
            g = (lambda t: float(t[b, f]) if f is not None else 0.0)              # noqa: E731
            n_exp, exp_cost = exp.get(s, (0, 0.0))
            row = {"path": self.offset + b, "week": k, "sku": s, "on_hand": float(on_hand[i]),
                   "backlog": float(backlog[f]) if f is not None else 0.0,
                   "demand": g(flows.demand.expand_as(flows.new_backlog)), "shipped": float(flows.shipped[b, i]),
                   "shortfall": g(flows.new_backlog), "cancelled": g(flows.cancelled),
                   "ordered": float(p.ordered.get(s, 0)), "n_orders": int(s in p.ordered),
                   "expedites": n_exp, "expedite_cost": exp_cost, "started": float(started[i]),
                   "receipts": float(receipts[i]), "in_transit": float(in_transit[i])}
            row.update(p.features.get(s, {}))
            self.records.append(row)


def _empty_overrides(paths: int, n: int, n_lines: int, plans: bool = True) -> dict[str, dict[str, np.ndarray]]:
    lags = range(1, POR_LAGS + 1) if plans else ()
    ns = [f"por_{k}_l{j}" for k in ("start", "firm", "req") for j in lags]
    res = [f"plan_{k}_l{j}" for k in ("cap", "load") for j in lags]
    return {NS: {c: np.zeros((paths, n)) for c in ns + ["safety_stock", "ss_boost_left"]},
            RES: {c: np.zeros((paths, n_lines)) for c in res}}
