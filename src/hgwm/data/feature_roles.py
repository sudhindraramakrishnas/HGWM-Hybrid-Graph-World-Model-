"""Role of every panel column — the leakage guard for training examples. [DOC §3.2, §4.2]

A panel row describes the CLOSE of week t. For a training example k the world
model sees the full state at the close of week k-1, plus only those week-k
columns that are known at the START of week k (scenario inputs and master data).

  static     master data / topology; never changes with time        -> start
  exogenous  scenario inputs the model does not control              -> start
             (demand, forecast, quoted LT,
             available capacity, prices, freight, fuel)
  state      close-of-week stock positions (on hand, backlog, pipeline) -> close
  outcome    what the week realised (capacity used, yield, trailing
             supplier stats) — operator labels, never week-k inputs  -> close
  derived    multi-hop features; known when all their sources are known
  hidden     the synthetic generator's own dials (a supplier's true OTIF / availability):
             kept in the tables for KPIs and tests, never a model input  -> never
             (Phase 6E: a real planner sees realised deliveries, not these)

Every column must have exactly one role; an unknown column raises, so a new
feature cannot silently leak into the inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from hgwm.graph.schema import DEM, NS, RES, SUP

STATIC, EXOGENOUS, STATE, OUTCOME, DERIVED, HIDDEN = "static", "exogenous", "state", "outcome", "derived", "hidden"
ROLES = (STATIC, EXOGENOUS, STATE, OUTCOME, DERIVED, HIDDEN)
START, CLOSE, NEVER = "start", "close", "never"
GLOBAL = "global"
_PIPE_PREFIX = "pipe_k"


class FeatureRoleError(ValueError):
    """A panel column has no role (or an inconsistent one)."""


@dataclass(frozen=True)
class Feature:
    role: str
    sources: tuple[str, ...] = ()        # derived only: columns it is computed from


_NS = {
    "on_hand": Feature(STATE), "backlog": Feature(STATE),
    "pipeline_open_qty": Feature(STATE), "safety_stock": Feature(STATE),
    "forecast": Feature(EXOGENOUS), "demand_actual": Feature(EXOGENOUS),
    "yield": Feature(OUTCOME),
    "is_finished": Feature(STATIC), "is_make": Feature(STATIC), "unit_cost": Feature(STATIC),
    "tier_depth": Feature(STATIC), "lead_time_eff": Feature(STATIC),
    "n_suppliers": Feature(STATIC), "single_source": Feature(STATIC),
    "explode_total": Feature(STATIC), "n_demand_streams": Feature(STATIC),
    "exploded_requirement": Feature(DERIVED, ("forecast",)),
    "demand_exposure_value": Feature(DERIVED, ("demand_actual", "unit_cost")),
    "dist_to_binding": Feature(DERIVED, ("utilization",)),
    "cover_weeks": Feature(DERIVED, ("on_hand", "pipeline_open_qty", "exploded_requirement")),
}
_RES = {
    "nominal_capacity": Feature(EXOGENOUS), "available_capacity": Feature(EXOGENOUS),
    "outage_share": Feature(EXOGENOUS), "capacity_mdm": Feature(STATIC),
    "overtime_capacity": Feature(EXOGENOUS),      # S&OP decision taken weeks earlier: known at the start
    "used": Feature(OUTCOME), "utilization": Feature(OUTCOME), "remaining_capacity": Feature(OUTCOME),
    "dist_to_binding": Feature(DERIVED, ("utilization",)),
}
_SUP = {
    "availability": Feature(HIDDEN), "otif": Feature(HIDDEN), "quoted_lt_wk": Feature(EXOGENOUS),
    "nominal_lt_wk": Feature(STATIC), "order_cost": Feature(STATIC), "n_skus_supplied": Feature(STATIC),
    "open_po_qty": Feature(STATE),
    "lt_realised_trailing": Feature(OUTCOME), "fill_rate_trailing": Feature(OUTCOME),
    "otif_realised_trailing": Feature(OUTCOME),
    # Phase 6E test E: the supplier delivery record (hgwm.operators.known.RECORD_FEATURES),
    # appended to the supplier nodes' encoder input; close-of-week values
    "on_time_4w": Feature(OUTCOME), "fill_4w": Feature(OUTCOME), "late_4w": Feature(OUTCOME),
    "on_time_13w": Feature(OUTCOME), "fill_13w": Feature(OUTCOME), "late_13w": Feature(OUTCOME),
    "dist_to_binding": Feature(DERIVED, ("utilization",)),
}
_DEM = {
    "forecast": Feature(EXOGENOUS), "demand_actual": Feature(EXOGENOUS),
    "dist_to_binding": Feature(DERIVED, ("utilization",)),
}
_GLOBAL_PREFIXES = ("price_",)
# Phase 6F: plans in force and decisions are close-of-week STATE; weekly history is OUTCOME.
_RICH_PREFIXES = {
    NS: (("por_", STATE), ("backlog_due", STATE), ("backlog_deferred", STATE), ("overdue_po_qty", STATE),
         ("next_promise_wk", STATE), ("priority_boost", STATE), ("hist_", OUTCOME),
         ("weeks_to_qend", STATE), ("ss_boost_left", STATE),       # 6G.2 (hgwm.encoder.outlook_state)
         ("sum_", OUTCOME)),                                       # 6G.6 (hgwm.encoder.history_summary)
    RES: (("plan_cap_", STATE), ("plan_load_", STATE), ("hist_", OUTCOME), ("sum_", OUTCOME)),
    SUP: (("hist_", OUTCOME), ("sum_", OUTCOME)),
}
_GLOBAL = {"freight_index": Feature(EXOGENOUS), "fuel_index": Feature(EXOGENOUS)}

_TABLES: Mapping[str, Mapping[str, Feature]] = MappingProxyType(
    {NS: _NS, RES: _RES, SUP: _SUP, DEM: _DEM, GLOBAL: _GLOBAL})


def feature(node_type: str, column: str) -> Feature:
    table = _TABLES.get(node_type)
    if table is None:
        raise FeatureRoleError(f"unknown node type {node_type!r}")
    if column in table:
        return table[column]
    if node_type == NS and column.startswith(_PIPE_PREFIX):
        return Feature(STATE)
    if node_type in _RICH_PREFIXES:                 # Phase 6F world-encoder inputs (hgwm.encoder.rich_state)
        for prefix, rich_role in _RICH_PREFIXES[node_type]:
            if column.startswith(prefix):
                return Feature(rich_role)
    if node_type == GLOBAL and column.startswith(_GLOBAL_PREFIXES):
        return Feature(EXOGENOUS)
    raise FeatureRoleError(f"{node_type}.{column} has no feature role; add it to feature_roles.py")


def role(node_type: str, column: str) -> str:
    return feature(node_type, column).role


def timing(node_type: str, column: str) -> str:
    """'start' if the week-t value is known at the start of week t, 'close' if only at its close,
    'never' for hidden columns."""
    return _timing(node_type, column, ())


def _timing(node_type: str, column: str, seen: tuple[str, ...]) -> str:
    if column in seen:
        raise FeatureRoleError(f"cyclic derived feature {node_type}.{column}")
    f = feature(node_type, column)
    if f.role == HIDDEN:
        return NEVER
    if f.role in (STATIC, EXOGENOUS):
        return START
    if f.role in (STATE, OUTCOME):
        return CLOSE
    # A derived feature's sources may live on another node type (dist_to_binding <- res.utilization).
    source_type = {"utilization": RES}
    parts = [_timing(source_type.get(s, node_type), s, seen + (column,)) for s in f.sources]
    if NEVER in parts:
        return NEVER
    return CLOSE if CLOSE in parts else START


def roles_for(node_type: str, columns: Iterable[str]) -> dict[str, str]:
    return {c: role(node_type, c) for c in columns}


def start_known_columns(node_type: str, columns: Iterable[str]) -> tuple[str, ...]:
    """Columns whose week-k value may be an input for example k (keeps column order)."""
    return tuple(c for c in columns if timing(node_type, c) == START)


def columns_with_role(node_type: str, columns: Iterable[str], wanted: str) -> tuple[str, ...]:
    if wanted not in ROLES:
        raise FeatureRoleError(f"unknown role {wanted!r}")
    return tuple(c for c in columns if role(node_type, c) == wanted)
