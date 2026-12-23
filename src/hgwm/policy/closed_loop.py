"""E1: closed-loop world-model rollouts - each week the policy decides from the predicted state.

  closed_loop_rollout   one member, B paths: decide -> world-model week -> observe, H weeks
  model_policy_run      all members (copies) x paths for one policy from one start week
  tendered              the stress condition on the world model's side (same demand as the generator)
"""
from __future__ import annotations

import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

import torch

from hgwm.datagen.policy_run import BaseRun
from hgwm.datagen.state import SimContext, SimState
from hgwm.encoder.rebuild import RebuildContext
from hgwm.graph.schema import NS
from hgwm.policy.planner import ModelPlanner
from hgwm.transition.inputs import WeekExogenous
from hgwm.transition.rollout_state import RolloutState, expand_state
from hgwm.transition.step import world_model_step
from hgwm.transition.week_operators import WeekOperators, WeekValues


def closed_loop_rollout(start: RolloutState, planner: ModelPlanner, exogenous: Mapping[int, WeekExogenous],
                        operators: WeekOperators, rc: RebuildContext, horizon: int) -> list[dict]:
    """Item-week records of every path (batched start [B, ...])."""
    state = start
    for k in range(start.week + 1, start.week + horizon + 1):
        exo = exogenous[k]
        actions, fates = planner.decide(state, k, exo, WeekValues.of(exo, rc).capacity)
        nxt, flows, _ = world_model_step(state, actions, replace(exo, fate_split=fates), operators, rc)
        state = replace(nxt, overrides=planner.observe(nxt, flows, k))
    return planner.records


DRAWS = ("shared", "separate")


def path_generator(dataset: str, t0: int, copy: int | None = None) -> torch.Generator:
    """Same random numbers for every policy from one start (paired comparison). `copy=None`: also the
    same for every copy (Sreedath, 17 Dec); with a copy number each copy gets its own numbers, so
    5 copies x 4 paths are 20 different sets of luck (scripts/e1_draws_test.py)."""
    key = dataset if copy is None else f"{dataset}|copy{copy}"
    return torch.Generator().manual_seed(zlib.crc32(f"{key}|{t0}|e2".encode()))


def model_policy_run(start: RolloutState, make_operators: Callable[[int, torch.Generator], WeekOperators],
                     members: int, samples: int, ctx: SimContext, base: BaseRun, snapshot: SimState,
                     exogenous: Mapping[int, WeekExogenous], rc: RebuildContext, horizon: int, dataset: str,
                     allocation_mode: str = "learned",
                     prepare: Callable[[RolloutState, torch.Generator, int], RolloutState] | None = None,
                     plan_columns: bool = True, draws: str = "shared") -> list[dict]:
    """`make_operators(m, generator)` builds member m's operators (fresh draws for every policy).
    `plan_columns`: the model reads the plan of record (the world model does; others do not).
    `draws`: "shared" (every copy the same random numbers) or "separate" (each copy its own)."""
    if draws not in DRAWS:
        raise ValueError(f"draws must be one of {DRAWS}, not {draws!r}")
    rows = []
    for m in range(members):
        gen = path_generator(dataset, start.week, m if draws == "separate" else None)
        ops = make_operators(m, gen)
        batched = expand_state(start, samples)
        if prepare is not None:
            batched = prepare(batched, gen, m)
        planner = ModelPlanner(ctx, base, rc.net, rc.net.lines, snapshot, samples, allocation_mode,
                               path_offset=m * samples, plan_columns=plan_columns)
        rows += closed_loop_rollout(batched, planner, exogenous, ops, rc, horizon)
    return rows


def tendered(exo: WeekExogenous, rc: RebuildContext, skus: Sequence[str], uplift: float) -> WeekExogenous:
    """Demand of `skus` x (1 + uplift), rounded as the generator does (also the observed demand row)."""
    net = rc.net
    fin = {s: f for f, s in enumerate(net.finished)}
    demand = exo.demand.clone()
    ns = exo.node_rows[NS].clone()
    col = rc.col(NS, "demand_actual")
    for s in skus:
        new = torch.round(demand[fin[s]] * (1 + uplift))
        demand[fin[s]] = new
        ns[net.index(s), col] = new
    return replace(exo, demand=demand, node_rows=MappingProxyType({**exo.node_rows, NS: ns}))
