"""Phase 6F.7: put a scenario into the world model's rollout.

Two ways a change reaches the model:
  apply_scenario(exo, scenario, index)   edits the week's inputs the way the generator would:
      line_outage        available capacity and outage share; known capacity / outage from the week
                         after planners learn of it (unannounced: once it has started)
      lead_time_requote  the supplier's quoted lead time
      supply_short       the supplier's availability (a hidden input; the operators do not read it)
      demand_spike/dip   finished-goods demand (bookkeeping and the demand columns)
  ScenarioOperators(inner, scenario, index)  wraps any week operators and applies the changes that
      have no input column, as stated assumptions on the operators' outcomes:
      lead_time_drift    orders placed in the window arrive `magnitude` weeks later
      supply_short       orders placed in the window are filled to at most the availability
      delivery_delay     orders placed in the rollout that would arrive in the window arrive at
                         max(lead time, quote) + k weeks (k late, never early)
  delay_open_orders(state, scenario, index)  the same delivery_delay rule on the orders already open
      at the start (after the open-order sampling of 6F.8b), so every delivery due in the window moves.

Effects follow the generator's formulas (events.shape_profile; capacity floor(installed x factor)).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from hgwm.datagen.events import Event, shape_profile
from hgwm.graph.schema import DEM, NS, RES, SUP
from hgwm.scenarios.spec import Scenario
from hgwm.transition.inputs import WeekExogenous
from hgwm.transition.rollout_state import DTYPE, RolloutState
from hgwm.transition.state import WMState
from hgwm.transition.week_operators import Outcomes


@dataclass(frozen=True)
class ScenarioIndex:
    """Names in the order of the model's rows."""
    skus: tuple[str, ...]                   # NS rows
    lines: tuple[str, ...]                  # RES rows
    suppliers: tuple[str, ...]              # SUP rows
    demand_skus: tuple[str, ...]            # DEM rows
    finished: tuple[str, ...]               # exo.demand
    supplier_of: tuple[str | None, ...]     # per NS row: supplier of a bought SKU, None for made
    columns: dict                           # node type -> {column name: index}

    @staticmethod
    def from_world(world) -> ScenarioIndex:
        t, rc = world.tensors, world.rc

        def names(node_type: str, prefix: str) -> tuple[str, ...]:
            ids = [str(x) for x in t.node_ids[node_type]]
            if not all(x.startswith(prefix) for x in ids):
                raise ValueError(f"{node_type} node ids do not start with {prefix!r}")
            return tuple(x[len(prefix):] for x in ids)
        skus, sups = names(NS, "ns_"), names(SUP, "sup_")
        if skus != tuple(world.net.skus):
            raise ValueError("NS rows are not in the network's SKU order")
        sm = rc.supplier_matrix
        sup_of = tuple(sups[int(sm[i].argmax())] if bool(rc.po_rows[i]) else None for i in range(len(skus)))
        cols = {k: {c: j for j, c in enumerate(v)} for k, v in t.feature_names.items()}
        return ScenarioIndex(skus, names(RES, "res_"), sups, names(DEM, "dem_"), tuple(world.net.finished),
                             sup_of, cols)

    def check_targets(self, scenario: Scenario) -> None:
        known = {"line_outage": self.lines, "demand_spike": self.finished, "demand_dip": self.finished}
        for e in scenario.events:
            pool = known.get(e.type, self.suppliers)
            missing = [x for x in e.targets if x not in pool]
            if missing:
                raise ValueError(f"{scenario.name}: unknown {e.type} targets {missing}")


def _strength(e: Event, week: int) -> float:
    return float(shape_profile(e, np.array([week]))[0])


def _known_by(e: Event, plan_week: int) -> bool:
    """Planners know the change when planning in `plan_week` (generator: known_capacity_factor)."""
    return plan_week >= e.week_start - e.announced_weeks


def apply_scenario(exo: WeekExogenous, scenario: Scenario, index: ScenarioIndex) -> WeekExogenous:
    """The week's inputs with the scenario's changes (new object; `exo` is not modified)."""
    w = exo.week
    active = [(e, _strength(e, w)) for e in scenario.events]
    active = [(e, s) for e, s in active if s > 0]
    if not active:
        return exo
    rows = {k: v.clone() for k, v in exo.node_rows.items()}
    demand = exo.demand.clone()
    known_cap = exo.known_capacity.clone() if exo.known_capacity is not None else None
    known_out = exo.known_outage.clone() if exo.known_outage is not None else None
    c = index.columns
    for e, s in active:
        if e.type == "line_outage":
            res = rows[RES]
            for line in e.targets:
                r = index.lines.index(line)
                nominal = float(res[r, c[RES]["nominal_capacity"]])
                over = float(res[r, c[RES]["overtime_capacity"]])
                base = max(float(res[r, c[RES]["available_capacity"]]) - over, 0.0)
                cut = float(np.floor(base * (1 - e.magnitude * s)))
                res[r, c[RES]["available_capacity"]] = cut + over
                res[r, c[RES]["outage_share"]] = 1 - cut / nominal if nominal > 0 else 0.0
                if known_cap is not None and _known_by(e, w - 1):
                    kb = max(float(known_cap[r]) - over, 0.0)
                    kc = float(np.floor(kb * (1 - e.magnitude * s)))
                    known_cap[r] = kc + over
                    if known_out is not None:
                        known_out[r] = max(1 - kc / nominal, 0.0) if nominal > 0 else 0.0
        elif e.type == "lead_time_requote":
            sup = rows[SUP]
            for name in e.targets:
                j = index.suppliers.index(name)
                nominal = float(sup[j, c[SUP]["nominal_lt_wk"]])
                q = c[SUP]["quoted_lt_wk"]
                sup[j, q] = max(float(sup[j, q]), nominal + float(np.rint(e.magnitude * s)))
        elif e.type == "supply_short":
            sup = rows[SUP]
            for name in e.targets:
                j = index.suppliers.index(name)
                a = c[SUP]["availability"]
                sup[j, a] = min(float(sup[j, a]), 1 - (1 - e.magnitude) * s)
        elif e.type in ("demand_spike", "demand_dip"):
            mult = 1 + e.magnitude * s
            for sku in e.targets:
                f = index.finished.index(sku)
                demand[f] = float(np.maximum(0.0, np.rint(float(demand[f]) * mult)))
                i = index.skus.index(sku)
                rows[NS][i, c[NS]["demand_actual"]] = float(np.rint(float(rows[NS][i, c[NS]["demand_actual"]]) * mult))
                if sku in index.demand_skus:
                    d = index.demand_skus.index(sku)
                    col = c[DEM]["demand_actual"]
                    rows[DEM][d, col] = float(np.rint(float(rows[DEM][d, col]) * mult))
        # lead_time_drift / delivery_delay: no input changes (the quote stays); see ScenarioOperators
    return replace(exo, node_rows=rows, demand=demand, known_capacity=known_cap, known_outage=known_out)


class ScenarioOperators:
    """Week operators with the scenario's stated delivery changes for orders placed in the window."""

    def __init__(self, inner, scenario: Scenario, index: ScenarioIndex):
        self.inner, self.scenario = inner, scenario
        n = len(index.skus)
        self._rows = {s: torch.tensor([index.supplier_of[i] == s for i in range(n)]) for s in index.suppliers}
        self._n = n
        self._sup_row = torch.tensor([index.suppliers.index(s) if s is not None else 0 for s in index.supplier_of])
        self._quote_col = index.columns[SUP]["quoted_lt_wk"]
        self._delays = tuple(e for e in scenario.events if e.type == "delivery_delay" and round(e.magnitude) > 0)

    def reset(self) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def adjustments(self, week: int) -> tuple[Tensor, Tensor]:
        """(extra weeks late [N], fill cap [N]) for orders placed in `week`."""
        extra = torch.zeros(self._n, dtype=DTYPE)
        cap = torch.ones(self._n, dtype=DTYPE)
        for e in self.scenario.events:
            s = _strength(e, week)
            if s <= 0:
                continue
            for name in e.targets:
                rows = self._rows.get(name)
                if rows is None:
                    continue
                if e.type == "lead_time_drift":
                    extra = extra + rows.to(DTYPE) * float(np.rint(e.magnitude * s))
                elif e.type == "supply_short":
                    cap = torch.where(rows, torch.minimum(cap, torch.tensor(1 - (1 - e.magnitude) * s, dtype=DTYPE)),
                                      cap)
        return extra, cap

    def delayed_lead(self, lead: Tensor, week: int, exo: WeekExogenous) -> Tensor:
        """delivery_delay on this week's orders: arrival in the window -> max(lead, quote) + k."""
        quote = exo.node_rows[SUP][:, self._quote_col].to(DTYPE)[self._sup_row]          # [N]
        for e in self._delays:
            rows = torch.zeros(self._n, dtype=torch.bool)
            for name in e.targets:
                rows = rows | self._rows.get(name, torch.zeros(self._n, dtype=torch.bool))
            arrival = week + lead
            hit = rows & (arrival >= e.week_start) & (arrival <= e.week_end)
            lead = torch.where(hit, torch.maximum(lead, quote) + float(round(e.magnitude)), lead)
        return lead

    def __call__(self, state, actions, exo, available) -> Outcomes:
        out = self.inner(state, actions, exo, available)
        extra, cap = self.adjustments(exo.week)
        if not bool((extra != 0).any()) and not bool((cap < 1).any()) and not self._delays:
            return out
        lead = out.order_lead + extra
        if self._delays:
            lead = self.delayed_lead(lead, exo.week, exo)
        lead = lead.clamp(1, state.wm.horizon)
        return replace(out, order_lead=lead, fill=out.fill * cap)    # generator: received = qty x availability


def delay_open_orders(state: RolloutState, scenario: Scenario, index: ScenarioIndex) -> RolloutState:
    """delivery_delay on the purchase orders open at the start: those from the event's suppliers that
    are expected in the window arrive at max(arrival, promised) + k. Quantities do not change; the
    pipeline is rebuilt from the order book."""
    delays = [e for e in scenario.events if e.type == "delivery_delay" and round(e.magnitude) > 0]
    if not delays:
        return state
    book, w = state.book, state.week
    arrival = book.arrival
    open_ = book.open_at(w)
    for e in delays:
        rows = torch.tensor([s in e.targets for s in index.supplier_of]).view(-1, 1)        # [N, 1]
        hit = open_ & rows & (arrival >= e.week_start) & (arrival <= e.week_end)
        arrival = torch.where(hit, torch.maximum(arrival, book.promised) + float(round(e.magnitude)), arrival)
    new = type(book)(book.base_week, book.qty, book.delivered, book.promised, arrival, book.exists)
    wm = WMState(state.wm.on_hand, new.physical(w, state.wm.horizon), state.wm.backlog)
    return replace(state, wm=wm, book=new)
