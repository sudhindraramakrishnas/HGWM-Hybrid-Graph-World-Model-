"""Multi-week rollouts and ensembles (Phase 6, task 6.5).

    rollout            H weeks from one (batched) state with one operator set
    ensemble_rollout   M ensemble members x S delay samples = M*S paths (decision D5)
    summarise          mean and P10 / P50 / P90 over the paths

Each week the predicted state is re-built into encoder inputs and re-encoded (no hidden
memory is carried; everything the next week needs is in the real-unit state).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from hgwm.encoder.rebuild import RebuildContext
from hgwm.transition.inputs import Policy, WeekExogenous
from hgwm.transition.rollout_state import DTYPE, RolloutState, expand_state
from hgwm.transition.state import WeekFlows
from hgwm.transition.step import world_model_step
from hgwm.transition.week_operators import Outcomes, WeekOperators

QUANTILES = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class Trajectory:
    weeks: tuple[int, ...]
    states: tuple[RolloutState, ...]
    flows: tuple[WeekFlows, ...]
    outcomes: tuple[Outcomes, ...]

    def series(self, rc: RebuildContext) -> dict[str, Tensor]:
        """Per-week quantities stacked as [H, ..., N] (backlog padded to N with zeros)."""
        net = rc.net

        def backlog(s: RolloutState) -> Tensor:
            z = torch.zeros(*s.batch, net.n, dtype=DTYPE)
            return z.index_copy(-1, net.finished_index, s.wm.backlog.total())
        cols = {
            "on_hand": [s.wm.on_hand for s in self.states],
            "backlog": [backlog(s) for s in self.states],
            "in_transit": [s.wm.pipeline.sum(-1) for s in self.states],
            "receipts": [f.receipts for f in self.flows],
            "started": [f.started for f in self.flows],
            "shipped": [f.shipped for f in self.flows],
        }
        return {k: torch.stack(v) for k, v in cols.items()}


def rollout(start: RolloutState, policy: Policy, exogenous: Mapping[int, WeekExogenous],
            operators: WeekOperators, rc: RebuildContext, horizon: int) -> Trajectory:
    state, states, flows, outs = start, [], [], []
    for _ in range(horizon):
        k = state.week + 1
        state, f, o = world_model_step(state, policy(state, k), exogenous[k], operators, rc)
        states.append(state)
        flows.append(f)
        outs.append(o)
    return Trajectory(tuple(s.week for s in states), tuple(states), tuple(flows), tuple(outs))


def ensemble_rollout(start: RolloutState, policy: Policy, exogenous: Mapping[int, WeekExogenous],
                     members: Sequence[WeekOperators], samples: int, rc: RebuildContext,
                     horizon: int, prepare: Callable[[RolloutState], RolloutState] | None = None
                     ) -> dict[str, Tensor]:
    """Series [H, M*S, N] over all members' paths (`start` must be unbatched). `prepare` turns each
    member's batched start into per-path starts (6F.8b: sampled outcomes of the open orders)."""
    prep = prepare or (lambda s: s)
    parts = [rollout(prep(expand_state(start, samples)), policy, exogenous, m, rc, horizon).series(rc)
             for m in members]
    return {k: torch.cat([p[k] for p in parts], dim=1) for k in parts[0]}


def summarise(series: Mapping[str, Tensor], path_dim: int = 1) -> dict[str, dict[str, Tensor]]:
    """Mean and P10 / P50 / P90 over the paths."""
    out = {}
    for name, v in series.items():
        q = torch.quantile(v, torch.tensor(QUANTILES, dtype=v.dtype), dim=path_dim)
        out[name] = {"mean": v.mean(path_dim), "p10": q[0], "p50": q[1], "p90": q[2]}
    return out


