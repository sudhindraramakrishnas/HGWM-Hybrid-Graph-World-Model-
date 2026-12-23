"""What a rollout is given each week: exogenous values and actions (decisions D2, D3).

  WeekExogenous   everything neither decided nor predicted: the node feature rows of the
                  week (demand, forecast, capacity incl. overtime / outages, supplier
                  quotes, safety stock, master data), prices / freight / fuel, the capacity
                  last week's plan expected (what the operators see, Phase 6E DA2), and
                  customer behaviour on a shortfall (fates, lump release, patience).
                  From history in the back-test (D2); from Phase 8 generators later.
  WeekActions     the production plan, purchase orders and expedites of one week.
  ActionSchedule  fixed actions for every week of the horizon: the actual decisions, or the
                  Supply POR (plan of record).
  Policy          anything returning a week's actions from the current state; a schedule
                  is the simplest policy. The planner (Phase 9) and the behaviour prior
                  (Phase 10) plug in here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Protocol

import numpy as np
import torch
from torch import Tensor

from hgwm.data.loader import PilotDataset
from hgwm.data.orders import PO_ID
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.known import KnownTables
from hgwm.transition.network import WMNetwork

if TYPE_CHECKING:                                   # pragma: no cover
    from hgwm.transition.replay import HistoryReplay
    from hgwm.transition.rollout_state import RolloutState

DTYPE = torch.float64


@dataclass(frozen=True)
class WeekExogenous:
    week: int
    node_rows: Mapping[str, Tensor]     # node type -> [n_t, F] raw feature rows of the week
    global_row: Tensor                  # [G]
    demand: Tensor                      # [F] finished-goods demand
    fate_split: Tensor                  # [F, 3] (or [B, F, 3] per path) on_time / cancel / lump share
    lump_release_in: Tensor             # [F] weeks until a new lump is released
    patience: Tensor                    # [F] weeks a cancel-fate lot waits
    known_capacity: Tensor | None = None   # [R] capacity expected at the start (None: the actual)
    known_outage: Tensor | None = None     # [R] stoppage share expected at the start


@dataclass(frozen=True)
class WeekActions:
    """plan / ordered may be [N] (same for every path) or [B, N] (one decision per path, E1).
    An expedite (SKU index, start week) applies to every path; (SKU index, start week, path) to one.
    `granted` [B, M] (optional): share of each made item's plan a fixed allocation rule grants;
    when given it replaces the learned / proportional allocation."""
    plan: Tensor                        # [..., N] production plan (made SKUs)
    ordered: Tensor                     # [..., N] purchase orders placed (bought SKUs)
    expedites: tuple[tuple[int, ...], ...] = ()   # (SKU index, start week of the order[, path])
    granted: Tensor | None = None


class Policy(Protocol):
    def __call__(self, state: "RolloutState", week: int) -> WeekActions: ...


@dataclass(frozen=True)
class ActionSchedule:
    """Fixed actions by week; usable as a Policy."""
    actions: Mapping[int, WeekActions]

    def __call__(self, state: "RolloutState", week: int) -> WeekActions:
        if week not in self.actions:
            raise KeyError(f"no scheduled actions for week {week}")
        return self.actions[week]

    @staticmethod
    def from_history(ds: PilotDataset, net: WMNetwork, weeks: range | list[int]) -> "ActionSchedule":
        """The decisions actually taken (production plan, orders, expedites)."""
        prod = ds.table("tx_production")
        pos = ds.table("tx_purchase_orders")
        ex = ds.table("tx_expedites").merge(pos[[PO_ID, "week_placed"]], on=PO_ID, how="left")
        out = {}
        for t in weeks:
            plan = _vector(net, prod[prod["week"] == t].groupby("sku")["plan"].sum())
            ordered = _vector(net, pos[pos["week_placed"] == t].groupby("sku")["qty_ordered"].sum())
            exp = tuple((net.index(r.sku), int(r.week_placed)) for r in ex[ex["week"] == t].itertuples(index=False))
            out[t] = WeekActions(plan, ordered, exp)
        return ActionSchedule(out)

    @staticmethod
    def from_por(ds: PilotDataset, net: WMNetwork, made_week: int, quote: Mapping[str, int],
                 horizon: int) -> "ActionSchedule":
        """Follow the Supply POR made at `made_week`: its planned starts, and the purchase orders
        implied by its planned (not yet firm) receipts, placed one quoted lead time earlier
        (`quote`: the supplier's quote per bought SKU at `made_week`)."""
        por = ds.table("tx_supply_plan")
        por = por[por["week_made"] == made_week]
        plan = {t: {} for t in range(made_week + 1, made_week + horizon + 1)}
        orders = {t: {} for t in plan}
        for r in por.itertuples(index=False):
            i = net.index(r.sku)
            if bool(net.is_make[i]) and r.target_week in plan:
                plan[r.target_week][r.sku] = float(r.planned_start)
            elif not bool(net.is_make[i]):
                new = float(r.planned_receipts) - float(r.firm_receipts)
                placed = int(r.target_week) - quote[r.sku]
                if new > 0 and placed in orders:
                    orders[placed][r.sku] = orders[placed].get(r.sku, 0.0) + new
        return ActionSchedule({t: WeekActions(_vector(net, plan[t]), _vector(net, orders[t])) for t in plan})


def _vector(net: WMNetwork, values: Mapping[str, float]) -> Tensor:
    return torch.tensor([float(values.get(s, 0.0)) for s in net.skus], dtype=DTYPE)


def exogenous_from_history(tensors: GraphTensors, replay: "HistoryReplay", week: int,
                           known: KnownTables | None = None) -> WeekExogenous:
    """The actual exogenous values of `week` (back-test, D2), the customer behaviour (D4), and the
    capacity planned for it at the start (`known`; without it the actual capacity counts as known)."""
    pos = tensors.week_position(week)
    rows = {t: torch.from_numpy(np.asarray(v[pos], dtype=np.float64)) for t, v in tensors.x.items()}
    n_fin = len(replay.net.finished)
    cap, outage = known.capacity_at(week, replay.net.lines) if known is not None else (None, None)
    return WeekExogenous(
        week=week, node_rows=rows, global_row=torch.from_numpy(np.asarray(tensors.global_x[pos], dtype=np.float64)),
        demand=replay._demand(week), fate_split=replay._fates(week),
        lump_release_in=torch.full((n_fin,), float(replay.release[week] - week), dtype=DTYPE),
        patience=replay.patience, known_capacity=cap, known_outage=outage)
