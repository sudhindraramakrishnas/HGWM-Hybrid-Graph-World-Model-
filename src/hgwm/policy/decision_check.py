"""E1, the P00 test: give the model-side planner each week's true state; compare its decisions with the log.

The state is reset to the truth every week, so nothing accumulates, and no learned operator is used:
a mismatch comes from the planner code (hgwm.policy.planner) or from what it is allowed to see.
Per week t the planner starts from the true close of t-1 and
  decides    orders and expedites of week t
  observes   the true week t (stock, backlog, shortfalls), then plans production and starts boosts
"""
from __future__ import annotations

from dataclasses import fields, replace

import pandas as pd

from hgwm.datagen.policy_rules import PolicyRule
from hgwm.datagen.policy_run import BaseRun
from hgwm.datagen.state import SimContext, SimState
from hgwm.datagen.supply import order_quantities
from hgwm.policy.planner import ModelPlanner
from hgwm.transition.history import HistoryWorld
from hgwm.transition.rollout_state import expand_state
from hgwm.transition.week_operators import WeekValues

PLAN, BOOST, EXPEDITE, EXPEDITE_KNOWN, ORDER, ORDER_ACTUAL = (
    "production plan", "safety stock boost", "expedite", "expedite (promised dates)", "order",
    "order (actual use known)")
DECISIONS = (PLAN, BOOST, EXPEDITE, EXPEDITE_KNOWN, ORDER, ORDER_ACTUAL)


def _rows(week: int, decision: str, logged: dict, p00: dict, causes: dict | None = None) -> list[dict]:
    """One row per item where the log or P00 acted (both idle: nothing to compare)."""
    causes = causes or {}
    return [{"week": week, "decision": decision, "item": item, "logged": logged.get(item, 0),
             "p00": p00.get(item, 0), "match": logged.get(item, 0) == p00.get(item, 0),
             "cause": "" if logged.get(item, 0) == p00.get(item, 0) else causes.get(item, "unexplained")}
            for item in sorted(set(logged) | set(p00)) if logged.get(item, 0) or p00.get(item, 0)]


def _expedites(actions, skus) -> dict[str, int]:
    return {f"PO-{skus[item[0]]}-{item[1]}": 1 for item in actions.expedites}


def _plans(queue, after: int) -> dict[str, int]:
    return {f"{sku} (week {w})": int(q) for (sku, w), q in queue.items() if w > after and q}


def _order_causes(world: HistoryWorld, flows, plan) -> dict[str, str]:
    """Parts whose actual use differed from the plan's: the log ordered after seeing it."""
    net = world.net
    planned = net.qty_per.to(plan.dtype) @ plan                  # [child, parent] x plan
    return {s: "actual use differed from plan" for i, s in enumerate(net.skus)
            if abs(float(planned[i]) - float(flows.consumed[i])) > 0.5}


def _orders_on_actual_use(state: SimState, world: HistoryWorld, flows, week: int, ctx: SimContext) -> dict[str, int]:
    """The same order rule on stock after the week's real use (what the log saw). Isolates the timing:
    if these match the log, planned instead of actual use is the only reason orders differ."""
    used = {s: float(flows.consumed[i]) for i, s in enumerate(world.net.skus)}
    seen = replace(state, on_hand={s: q - used[s] for s, q in state.on_hand.items()})
    return {s: int(q) for s, (q, _, _) in order_quantities(seen, week, ctx).items()}


def check_week(ctx: SimContext, base: BaseRun, world: HistoryWorld, orders: dict, expedites: dict, week: int
               ) -> list[dict]:
    """P00 against the log in one week. `base` holds the true states of `week - 1` and `week`;
    `orders` {sku: units} and `expedites` {po_id: 1} are the log's planner decisions of the week."""
    pctx = replace(ctx, policy=PolicyRule("P00", anchor_week=week))
    before, after, exo = base.snapshots[week - 1], base.snapshots[week], world.exogenous(week)
    capacity = WeekValues.of(exo, world.rc).capacity

    def planner() -> ModelPlanner:
        return ModelPlanner(pctx, base, world.rc.net, world.rc.net.lines, before, 1, plan_columns=False)

    p = planner()
    actions, _ = p.decide(expand_state(world.state_at(week - 1), 1), week, exo, capacity)
    known, _ = planner().decide(expand_state(world.state_at(week - 1, known_only=True), 1), week, exo, capacity)
    _, flows = world.actual(week)
    on_actual = _orders_on_actual_use(p.memory[0], world, flows, week, pctx)
    batched = type(flows)(**{f.name: getattr(flows, f.name).unsqueeze(0) for f in fields(flows)})
    p.observe(expand_state(world.state_at(week), 1), batched, week)
    mine, skus = p.memory[0], world.net.skus

    ordered = {s: int(actions.ordered[0, i]) for i, s in enumerate(skus) if float(actions.ordered[0, i])}
    return (_rows(week, PLAN, _plans(after.plan_queue, week), _plans(mine.plan_queue, week))
            # items only: the log also carries a "capacity" label here, which no rule reads
            + _rows(week, BOOST, {s: w for s, w in after.boost_until.items() if w >= week and s in skus},
                    {s: w for s, w in mine.boost_until.items() if w >= week and s in skus})
            + _rows(week, EXPEDITE, expedites, _expedites(actions, skus))
            + _rows(week, EXPEDITE_KNOWN, expedites, _expedites(known, skus),
                    {k: "true arrival date not known" for k in {**expedites, **_expedites(known, skus)}})
            + _rows(week, ORDER, orders, ordered, _order_causes(world, flows, actions.plan[0]))
            + _rows(week, ORDER_ACTUAL, orders, on_actual))


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per decision type: how many the log or P00 took, and how many agree exactly."""
    g = rows.groupby("decision")
    out = pd.DataFrame({"decisions": g.size(), "match": g["match"].sum(),
                        "only_in_log": g.apply(lambda d: int(((d["logged"] != 0) & (d["p00"] == 0)).sum()),
                                               include_groups=False),
                        "only_in_p00": g.apply(lambda d: int(((d["logged"] == 0) & (d["p00"] != 0)).sum()),
                                               include_groups=False),
                        "unexplained": g["cause"].apply(lambda c: int((c == "unexplained").sum()))})
    out["different_value"] = out["decisions"] - out["match"] - out["only_in_log"] - out["only_in_p00"]
    out["match_pct"] = (100 * out["match"] / out["decisions"]).round(2)
    return out.reindex([d for d in DECISIONS if d in out.index])
