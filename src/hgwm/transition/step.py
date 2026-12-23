"""One world-model week, in the paper's Appendix B order (Phase 6, task 6.4).

    state (close of week k-1)
      1. this week's arrivals -> material available
      2. operators: encode the state -> allocation -> production -> yield; lead time + fill
      3. expedites: the chosen orders arrive one week earlier
      4. exact bookkeeping (Phase 4): consume, produce, receive, ship, age the backlog
      5. order book: new purchase orders and component lots; trailing supplier stats
    -> state (close of week k), the week's flows and the operator outcomes

Conservation is checked inside the bookkeeping on every call.
"""
from __future__ import annotations

import torch
from torch import Tensor

from hgwm.encoder.rebuild import RebuildContext
from hgwm.transition.inputs import WeekActions, WeekExogenous
from hgwm.transition.rollout_state import DTYPE, RolloutState, trailing_supplier
from hgwm.transition.state import WeekFlows
from hgwm.transition.week import WeekInputs, bookkeeping_step
from hgwm.transition.week_operators import Outcomes, WeekOperators, WeekValues


def _b(v: Tensor, batch: tuple[int, ...]) -> Tensor:
    return v.to(DTYPE).expand(*batch, *v.shape)


def _bn(v: Tensor, batch: tuple[int, ...], dims: int) -> Tensor:
    """Expand a value whose own shape has `dims` dims, given unbatched or already per path."""
    return v.to(DTYPE).expand(*batch, *v.shape[v.dim() - dims:])


def expedite_moves(state: RolloutState, actions: WeekActions, week: int) -> tuple[Tensor, Tensor]:
    """Pipeline moves [..., N, L] (after this week's advance) and the book slots they come from.

    An expedite applies only to an order still open that would arrive in week+2 or later
    (it cannot come earlier than next week); otherwise it is skipped - in a rollout the
    predicted arrival may differ from the one the decision was taken on.
    """
    book, horizon = state.book, state.wm.horizon
    mask = torch.zeros_like(book.exists)
    for item in actions.expedites:
        sku, placed = item[0], item[1]
        s = placed - book.base_week
        if not 0 <= s < book.slots:
            continue
        if len(item) > 2:                                   # one path only
            p = item[2]
            ok = book.exists[p, sku, s] & (book.arrival[p, sku, s] >= week + 2)
            mask[p, sku, s] = mask[p, sku, s] | ok
        else:
            ok = book.exists[..., sku, s] & (book.arrival[..., sku, s] >= week + 2)
            mask[..., sku, s] = mask[..., sku, s] | ok
    ahead = (book.arrival - week - 1).clamp(0, horizon - 1).long()
    onehot = torch.nn.functional.one_hot(ahead, horizon).to(DTYPE)
    moves = (onehot * torch.where(mask, book.delivered, torch.zeros_like(book.delivered)).unsqueeze(-1)).sum(-2)
    return moves, mask


def world_model_step(state: RolloutState, actions: WeekActions, exo: WeekExogenous, operators: WeekOperators,
                     rc: RebuildContext) -> tuple[RolloutState, WeekFlows, Outcomes]:
    k, b, net = state.week + 1, state.batch, rc.net
    if exo.week != k:
        raise ValueError(f"exogenous values are for week {exo.week}, the step is week {k}")
    available = state.wm.on_hand + state.wm.pipeline[..., 0]
    out = operators(state, actions, exo, available)
    moves, exp_mask = expedite_moves(state, actions, k)

    x = WeekInputs(started=out.started, yield_frac=out.yield_frac, wip_lead=out.wip_lead,
                   ordered=_bn(actions.ordered, b, 1), fill_ratio=out.fill, order_lead=out.order_lead,
                   expedite_moves=moves, demand=_b(exo.demand, b), fate_split=_bn(exo.fate_split, b, 2),
                   lump_release_in=_b(exo.lump_release_in, b), patience=exo.patience.to(DTYPE),
                   whole_units=out.whole_units)
    wm, flows = bookkeeping_step(state.wm, x, net)

    quote = WeekValues.of(exo, rc).quote
    ordered = x.ordered
    book = state.book.expedite(exp_mask)
    book = book.place(k, (ordered > 0) & ~net.is_make, ordered, ordered - flows.supplier_short,
                      _b(quote + k, b), k + out.order_lead)
    lots = (flows.good > 0) & net.is_component_make
    book = book.place(k, lots, flows.good, flows.good, _b(rc.lead_eff + k, b), k + out.wip_lead)

    trailing = trailing_supplier(book, k, rc.trailing_window, rc.supplier_matrix, rc.po_rows, state.trailing)
    used = out.started @ net.line_of.to(DTYPE)
    nxt = RolloutState(week=k, wm=wm, book=book, trailing=trailing, used=used,
                       yield_week=out.yield_feature, observed=exo,
                       line_memory=out.line_memory, supplier_patch=out.supplier_patch)
    return nxt, flows, out
