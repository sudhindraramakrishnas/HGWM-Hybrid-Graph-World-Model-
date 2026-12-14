"""One week of fixed bookkeeping, given the realised operator outputs. [DOC Appendix B]

Order (same as the generator and Appendix B):
  1. pipeline advance: bucket 0 arrives (purchase orders + finished WIP)
  2. expedites pull open orders one week earlier
  3. production: consume components for started units; good = started x yield;
     finished goods into stock, made components into WIP
  4. new purchase orders enter the pipeline at their realised arrival week
  5. ship and settle the backlog
Stock and pipeline conservation are checked every week; a violation raises.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from hgwm.transition.backlog import settle_balance
from hgwm.transition.bookkeeping import (
    add_output,
    apply_yield,
    assert_conserved,
    consume,
    dispatch_orders,
    expedite,
    pipeline_advance,
    stock_residual,
)
from hgwm.transition.network import WMNetwork
from hgwm.transition.state import WeekFlows, WMState


@dataclass(frozen=True)
class WeekInputs:
    """Actions, exogenous values and operator outputs for one week ([..., N] unless noted)."""
    started: torch.Tensor           # units started (production operator, <= feasible)
    yield_frac: torch.Tensor        # good / started (yield operator)
    wip_lead: torch.Tensor          # weeks until a made component lot completes
    ordered: torch.Tensor           # purchase orders placed (action)
    fill_ratio: torch.Tensor        # share of the order the supplier will deliver
    order_lead: torch.Tensor        # weeks until the order arrives (lead-time operator)
    expedite_moves: torch.Tensor    # [..., N, L] units pulled one week earlier
    demand: torch.Tensor            # [..., F]
    fate_split: torch.Tensor        # [..., F, 3] on_time / cancel / lump share of a shortfall
    lump_release_in: torch.Tensor   # [..., F] weeks until a new lump is released
    patience: torch.Tensor          # [F] weeks a cancel-fate lot waits
    whole_units: bool = False       # round good output to whole units (history replay)


def bookkeeping_step(state: WMState, x: WeekInputs, net: WMNetwork) -> tuple[WMState, WeekFlows]:
    opening = state.on_hand
    pipe_before = state.pipeline.sum(dim=-1)

    receipts, pipeline = pipeline_advance(state.pipeline)
    on_hand = opening + receipts
    pipeline = expedite(pipeline, x.expedite_moves)

    on_hand, consumed = consume(on_hand, x.started, net)
    good = apply_yield(x.started, x.yield_frac, x.whole_units)
    on_hand, pipeline, produced = add_output(on_hand, pipeline, good, x.wip_lead, net)
    pipeline, short = dispatch_orders(pipeline, x.ordered, x.fill_ratio, x.order_lead)

    fin = net.finished_index
    settled = settle_balance(on_hand[..., fin], state.backlog, x.demand, x.fate_split,
                             x.lump_release_in, x.patience)
    on_hand = on_hand.index_copy(-1, fin, settled.on_hand_finished)
    shipped = torch.zeros_like(on_hand).index_copy(-1, fin, settled.shipped)

    assert_conserved(stock_residual(opening, on_hand, receipts, produced, consumed, shipped), "stock")
    wip = torch.where(net.is_component_make, good, torch.zeros_like(good))
    assert_conserved(pipe_before - receipts + wip + (x.ordered - short) - pipeline.sum(dim=-1), "pipeline")

    flows = WeekFlows(
        receipts=receipts, started=x.started, good=good, produced=produced, consumed=consumed,
        shipped=shipped, ordered=x.ordered, supplier_short=short, demand=x.demand,
        new_backlog=settled.new_backlog, shipped_from_backlog=settled.shipped_from_backlog,
        released_lump=settled.released_lump, cancelled=settled.cancelled,
    )
    return WMState(on_hand=on_hand, pipeline=pipeline, backlog=settled.backlog), flows
