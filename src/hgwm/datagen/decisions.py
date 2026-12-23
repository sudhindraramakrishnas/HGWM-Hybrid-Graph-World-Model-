"""What an ordering decision looked at, per bought part (E2: distance from past practice).

  cover        weeks of cover: (on hand + orders due by next week - 2 weeks of need) / weekly need
  order_ratio  quantity ordered / weekly need
  open_cover   open order quantity / weekly need
  expedite     1 if an order of the part was expedited this week
"""
from __future__ import annotations

from typing import Mapping

from hgwm.datagen.planning import requirement
from hgwm.datagen.state import SimContext, SimState


def decision_features(view: SimState, t: int, ctx: SimContext, ordered: Mapping[str, float],
                      expedited: set[str]) -> dict[str, dict[str, float]]:
    """Per bought part: what the decision looked at (for the distance from past practice)."""
    i = ctx.tl.index(t)
    spec = ctx.cfg.operations.expedite
    out = {}
    for s in ctx.net.bought:
        weekly = max(requirement(ctx, s, i - 1, i, view), 1e-9)
        open_qty = sum(po.qty_ordered for po in view.open_pos if po.sku == s)
        incoming = sum(po.qty_ordered for po in view.open_pos if po.sku == s and po.promised_week <= t + 1)
        projected = view.on_hand[s] + incoming - spec.lookahead_weeks * weekly
        out[s] = {"cover": projected / weekly, "order_ratio": float(ordered.get(s, 0)) / weekly,
                  "open_cover": open_qty / weekly, "expedite": float(s in expedited)}
    return out
