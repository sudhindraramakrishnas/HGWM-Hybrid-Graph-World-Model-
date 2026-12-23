"""Phase 6F.8: the world model (6F world encoder + operator heads) as one week's operators.

Same interface as Phase 6's ModelOperators (hgwm.transition.week_operators.WeekOperators), so the
rollout, ensemble and bookkeeping code is unchanged. Each week:
  1. rebuild the world model's inputs from the rollout state + the week's plan (WorldInputs)
  2. encode once: stage 1 (state) -> stage 2 (plan, physics) -> h per item, joined with its line /
     supplier
  3. allocation -> production -> yield for made items, through the fixed limits (apply.py);
     yield now comes from the yield head (Phase 6 used a constant)
  4. delay class (sampled, decision D5, or the most likely) + fill for this week's purchase orders
6F.8b: with `noise` (ResidualPools) and sample=True, allocation, throughput, yield and fill are
drawn as prediction + a residual from the validation weeks, so the bands reflect their error too.
A persistent share holds one draw per path and item for the whole rollout: use one WorldOperators
per rollout (or call `reset()`).
"""
from __future__ import annotations

import torch
from torch import Tensor

from hgwm.encoder.rebuild import RebuildContext
from hgwm.operators.apply import run_lead_time, run_production_chain
from hgwm.operators.heads import delay_mode
from hgwm.operators.known import supplier_record_book
from hgwm.transition.inputs import WeekActions, WeekExogenous
from hgwm.transition.residuals import ResidualPools
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.week_operators import Outcomes, WeekValues, _b, _bn, _Fixed, rule_allocation
from hgwm.transition.world_inputs import WorldInputs


class WorldOperators(_Fixed):
    """One trained world-model ensemble member. `sample=False` uses the most likely delay."""

    def __init__(self, model, inputs: WorldInputs, rc: RebuildContext, constant_yield: Tensor,
                 generator: torch.Generator | None = None, sample: bool = True, horizon: int = 16,
                 noise: ResidualPools | None = None):
        super().__init__(rc, constant_yield, horizon)
        if getattr(model, "condition", None) is None:
            raise TypeError("WorldOperators needs a WorldOperatorModel (hgwm.encoder.world)")
        self.model, self.inputs = model.eval(), inputs
        self.generator, self.sample, self.noise = generator, sample, noise
        self._held: dict[str, Tensor] = {}

    def reset(self) -> None:
        """Forget the persistent draws (start a new rollout)."""
        self._held = {}

    def _noisy(self, op: str, pred: Tensor) -> Tensor:
        if self.noise is None or not self.sample:
            return pred
        held = None
        if self.noise.persistent > 0:
            if op not in self._held or self._held[op].shape != pred.shape:
                self._held[op] = self.noise.pools[op].draw(pred, self.generator)
            held = self._held[op]
        return self.noise.sample(op, pred, self.generator, held)

    def encode(self, state: RolloutState, actions: WeekActions, exo: WeekExogenous, available: Tensor) -> Tensor:
        """What the heads read per item: [*batch, N, 2 x hidden + 4]."""
        bank = self.inputs.bank(state, actions, exo, available)
        latent = self.model.encode(bank, torch.arange(bank.n_graphs))
        return latent.reshape(*state.batch, self.rc.net.n, latent.shape[-1])

    def record(self, state: RolloutState) -> Tensor:
        """Each bought SKU's supplier delivery record at the close of the state's week [*batch, N, 6]."""
        rc = self.rc
        per_sup = supplier_record_book(state.book, state.week, rc.supplier_matrix, rc.po_rows)
        return torch.einsum("...sk,ns->...nk", per_sup, rc.supplier_matrix.to(per_sup.dtype))

    @torch.no_grad()
    def __call__(self, state, actions, exo, available) -> Outcomes:
        b, v, heads, net = state.batch, WeekValues.of(exo, self.rc), self.model.heads, self.rc.net
        lat = self.encode(state, actions, exo, available)
        lat_made, lat_bought = lat[..., self.ctx.made, :], lat[..., self.ctx.bought, :]
        chain = run_production_chain(_bn(actions.plan, b, 1), available, _b(v.capacity, b), _b(v.known_outage, b),
                                     self.ctx, rule_allocation(actions, lambda f: self._noisy(
                                         "allocation", heads.allocation(lat_made, f))),
                                     lambda f: self._noisy("production", heads.production(lat_made, f)),
                                     lambda f: self._noisy("yield", heads.yield_(lat_made, f)),
                                     feature_capacity=_b(v.known_capacity, b))

        patch = self._patch(state, self.generator) if self.sample else None

        def delay_fn(f):
            probs = heads.lead_time(lat_bought, f)[0]
            return self._delay(probs, patch, self.generator) if self.sample else delay_mode(probs)
        out = run_lead_time(_bn(actions.ordered, b, 1), _b(v.quote, b), self.record(state),
                            _b(v.requirement, b), _b(v.freight, b).unsqueeze(-1), _b(v.fuel, b).unsqueeze(-1),
                            self.ctx, delay_fn, lambda f: self._noisy("fill", heads.lead_time(lat_bought, f)[1]))
        y = torch.ones(*b, net.n, dtype=DTYPE).index_copy(-1, self.ctx.made, chain.yield_frac.to(DTYPE))
        done = Outcomes(started=chain.started.to(DTYPE), yield_frac=y, yield_feature=y,
                        wip_lead=_b(self.wip_lead, b), fill=out.fill.to(DTYPE),
                        order_lead=out.lead_time.clamp(1, self.horizon).to(DTYPE), supplier_patch=patch)
        return self._lots(done, state, v.capacity, self.generator) if self.sample else done
