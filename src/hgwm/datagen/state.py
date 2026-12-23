"""Immutable simulation state and the static network context."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

import numpy as np

from hgwm.datagen.calendar import Timeline
from hgwm.datagen.config import GeneratorConfig
from hgwm.datagen.exogenous import Exogenous
from hgwm.datagen.policy_rules import PolicyRule
from hgwm.graph.features import bom_explode


class ConservationError(AssertionError):
    """A simulated week broke unit conservation (stock or backlog) or went negative."""


@dataclass(frozen=True)
class PurchaseOrder:
    sku: str
    supplier: str
    week_placed: int
    qty_ordered: int
    qty_to_receive: int      # what the supplier will actually ship (unknown to planners)
    promised_week: int
    arrival_week: int
    expedited: bool = False

    @property
    def po_id(self) -> str:
        """One order per SKU per week at most, so SKU + week placed is a unique PO number."""
        return f"PO-{self.sku}-{self.week_placed}"


@dataclass(frozen=True)
class WipLot:
    sku: str
    start_week: int
    plan: int
    qty: int                 # good units in this lot
    yield_: float
    planned_arrival: int     # start + make lead time + transfer
    arrival_week: int        # actual (may stretch when the line is overloaded)


@dataclass(frozen=True)
class BacklogLot:
    sku: str
    created_week: int
    qty: int
    disposition: str        # on_time | lump | cancel
    due_week: int           # first week it may ship
    cancel_week: int | None # cancelled if still open at the end of this week (None = never)


@dataclass(frozen=True)
class SimState:
    on_hand: Mapping[str, int]
    open_pos: tuple[PurchaseOrder, ...]
    wip: tuple[WipLot, ...]
    backlog_lots: tuple[BacklogLot, ...]
    ss_base: Mapping[str, int]                  # safety stock from the last review
    boost_until: Mapping[str, int]              # over-reaction active through this week
    plan_queue: Mapping[tuple[str, int], int]   # frozen production plans (sku, week) -> qty
    # S&OP decisions in force (empty until the first monthly cycle)
    consensus_delta: Mapping[tuple[str, int], float] = MappingProxyType({})  # (sku, week) -> consensus - forecast
    overtime: Mapping[str, tuple[int, int, int]] = MappingProxyType({})      # line -> (first, last week, units/wk)
    priority_boost: Mapping[str, tuple[int, float]] = MappingProxyType({})   # sku -> (until week, factor)
    # how ss_base was set at the last review: sku -> (sigma, protection weeks, review week)
    ss_basis: Mapping[str, tuple[float, int, int]] = MappingProxyType({})
    # data v3.1: shortfall flags of each pump's recent weeks (H4, newest last) and wear per line (H5)
    recent_short: Mapping[str, tuple[int, ...]] = MappingProxyType({})
    line_wear: Mapping[str, float] = MappingProxyType({})

    def backlog(self, sku: str) -> int:
        return sum(lot.qty for lot in self.backlog_lots if lot.sku == sku)


@dataclass(frozen=True)
class Network:
    skus: tuple[str, ...]
    finished: tuple[str, ...]
    bought: tuple[str, ...]
    children: Mapping[str, tuple[tuple[str, int], ...]]   # direct BOM children
    parents: Mapping[str, tuple[tuple[str, int], ...]]    # direct BOM parents (MRP)
    explode: Mapping[str, Mapping[str, float]]            # finished -> {sku: qty per unit}
    lead_eff: Mapping[str, int]                           # make lead time (+ transfer)
    supplier_of: Mapping[str, str]
    line_of: Mapping[str, str]
    line_order: tuple[str, ...]                           # assembly lines first
    makes: Mapping[str, tuple[str, ...]]
    line_groups: tuple[tuple[str, ...], ...] = ()          # lines run (and rationed) together


@dataclass(frozen=True)
class SimContext:
    cfg: GeneratorConfig
    tl: Timeline
    exo: Exogenous
    net: Network
    lump_due: np.ndarray       # timeline index -> week a deferred (lump) backlog ships
    quarter: np.ndarray        # timeline index -> fiscal quarter 1..4
    month_end: np.ndarray      # timeline index -> True in the last week of a month (S&OP cycle)
    # Diagnostics only (Phase 6E ceiling): called with (kind, record) for every supplier
    # response and line week. It never changes what is generated.
    trace: Callable[[str, dict], None] | None = None
    # E1 (policy evaluation): the planning policy's knobs; None = the logged rules, unchanged
    policy: "PolicyRule | None" = None


def overtime_units(state: "SimState", line: str, t: int) -> int:
    """Extra capacity units from S&OP overtime in force on `line` in week `t`."""
    first, last, units = state.overtime.get(line, (0, -1, 0))
    return units if first <= t <= last else 0


def priority_factor(state: "SimState", sku: str, t: int) -> float:
    until, factor = state.priority_boost.get(sku, (-10 ** 9, 1.0))
    return factor if t <= until else 1.0


def frozen(d: Mapping) -> Mapping:
    return MappingProxyType(dict(d))


def add_counts(base: Mapping[str, int], delta: Mapping[str, int], sign: int = 1) -> Mapping[str, int]:
    """New mapping with `delta` added (or subtracted) — never mutates `base`."""
    out = dict(base)
    for k, v in delta.items():
        out[k] = out.get(k, 0) + sign * int(v)
    return MappingProxyType(out)


def build_network(cfg: GeneratorConfig) -> Network:
    net = cfg.network
    children: dict[str, list[tuple[str, int]]] = {}
    parents: dict[str, list[tuple[str, int]]] = {}
    for parent, child, qty in net.bom:
        children.setdefault(parent, []).append((child, int(qty)))
        parents.setdefault(child, []).append((parent, int(qty)))
    float_children = {p: tuple((c, float(q)) for c, q in kids) for p, kids in children.items()}
    stop = frozenset(net.bought)
    explode = {fg: frozen({fg: 1.0} | bom_explode(fg, float_children, stop_at=stop)) for fg in net.finished}
    lead_eff = {s: v.lead_time_wk + (net.mfg_transfer_wk if v.make_or_buy == "make"
                                      and v.type != "finished" else 0)
                for s, v in net.skus.items()}
    line_order = tuple(sorted(net.lines, key=lambda line: (
        0 if any(p in net.finished for p in net.lines[line].makes) else 1, line)))
    line_groups = _line_groups(net, line_order)
    return Network(
        skus=tuple(net.skus),
        finished=net.finished,
        bought=net.bought,
        children=frozen({p: tuple(c) for p, c in children.items()}),
        parents=frozen({c: tuple(p) for c, p in parents.items()}),
        explode=frozen(explode),
        lead_eff=frozen(lead_eff),
        supplier_of=frozen({s: v.source for s, v in net.skus.items() if v.make_or_buy == "buy"}),
        line_of=frozen({s: v.source for s, v in net.skus.items() if v.make_or_buy == "make"}),
        line_order=line_order,
        makes=frozen({line: tuple(sorted(spec.makes)) for line, spec in net.lines.items()}),
        line_groups=line_groups,
    )


def _line_groups(net, line_order: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    """Assembly lines (making finished goods) form one group, parts lines another. Lines in a
    group share stock in the same week, so none may consume what another line of its group makes."""
    assembly = tuple(line for line in line_order
                     if any(net.skus[p].type == "finished" for p in net.lines[line].makes))
    parts = tuple(line for line in line_order if line not in assembly)
    groups = tuple(g for g in (assembly, parts) if g)
    made_by = {p: line for line, spec in net.lines.items() for p in spec.makes}
    bom_children: dict[str, set[str]] = {}
    for parent, child, _ in net.bom:
        bom_children.setdefault(parent, set()).add(child)
    for group in groups:
        for line in group:
            for p in net.lines[line].makes:
                clash = {c for c in bom_children.get(p, ()) if made_by.get(c) in group}
                if clash:
                    raise ValueError(f"{p} on {line} consumes {sorted(clash)} made in the same line group")
    return groups


def lump_due_weeks(tl: Timeline, min_wait: int = 2) -> np.ndarray:
    """For each week: the quarter-end week a deferred backlog ships in (>= week + min_wait)."""
    pos = tl.fiscal_positions()
    key = pos.fy_end * 10 + pos.quarter
    ts = tl.ts
    quarter_end = np.array([ts[np.flatnonzero(key == k)].max() for k in key])
    ends = np.unique(quarter_end)
    out = np.empty(len(ts), dtype=np.int64)
    for i, t in enumerate(ts):
        later = ends[ends >= t + min_wait]
        out[i] = later[0] if later.size else ts[-1] + min_wait
    return out
