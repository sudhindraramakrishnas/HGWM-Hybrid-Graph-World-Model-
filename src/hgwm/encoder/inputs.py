"""What the encoder reads, and how each input is rebuilt during a rollout. [DOC §4.3, §4.4]

The encoder sees the state at the close of week k-1: every node feature column of the
graph tensors, plus the graph-level series (prices, freight, fuel). Week-k exogenous
values go to the operators, not to the encoder (Appendix B: z = encoder(s)).

During a multi-week rollout (Phase 6) the world model must rebuild these inputs from
its own state after every step ("re-encoding"). Each column is tagged with where its
value then comes from:

  static    master data / topology - never changes
  state     the bookkept real-unit state (on hand, backlog, pipeline, open orders)
  scenario  the exogenous scenario for that week (demand, forecast, capacity, prices ...)
  policy    a planner setting held over the horizon unless the plan changes it (safety stock)
  rollout   recomputed from the last step's flows plus a short memory (utilization,
            yield, trailing supplier stats, cover, distance to binding)

The recompute function itself is built in Phase 6; this module fixes the contract.
"""
from __future__ import annotations

from typing import Mapping

from hgwm.data import feature_roles as fr

STATIC, STATE, SCENARIO, POLICY, ROLLOUT = "static", "state", "scenario", "policy", "rollout"
TAGS = (STATIC, STATE, SCENARIO, POLICY, ROLLOUT)
MEMORY_WEEKS = 4            # trailing supplier stats need the last 4 weeks of receipts
_POLICY_COLUMNS = {("ns", "safety_stock")}
_BY_ROLE = {fr.STATIC: STATIC, fr.STATE: STATE, fr.EXOGENOUS: SCENARIO,
            fr.OUTCOME: ROLLOUT, fr.DERIVED: ROLLOUT, fr.HIDDEN: SCENARIO}   # hidden: zeroed by the scaler


def rebuild_tag(node_type: str, column: str) -> str:
    """Where the value of `column` comes from when the world model re-encodes its own state."""
    if (node_type, column) in _POLICY_COLUMNS:
        return POLICY
    return _BY_ROLE[fr.role(node_type, column)]


def rebuild_tags(feature_names: Mapping[str, tuple[str, ...]],
                 global_names: tuple[str, ...] = ()) -> dict[str, dict[str, str]]:
    out = {t: {c: rebuild_tag(t, c) for c in names} for t, names in feature_names.items()}
    if global_names:
        out[fr.GLOBAL] = {c: rebuild_tag(fr.GLOBAL, c) for c in global_names}
    return out
