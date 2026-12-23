"""Read the E1 policy list (docs/policies_e1.xlsx, tab Policies) into PolicyRule objects."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from hgwm.datagen.policy_rules import PolicyRule

SHEET = "Policies"
COLUMNS = ("policy_id", "safety_stock_mult", "order_size_mult", "review_weeks", "expedite_rule",
           "expedite_cover_weeks", "allocation_rule", "in_e4")


def load_policies(path: str | Path) -> dict[str, PolicyRule]:
    """policy_id -> PolicyRule, in file order. Raises ValueError on a bad row."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"policy list not found: {path}")
    df = pd.read_excel(path, sheet_name=SHEET)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    out = {}
    for r in df.itertuples(index=False):
        cover = None if r.expedite_cover_weeks is None or (isinstance(r.expedite_cover_weeks, float)
                                                           and math.isnan(r.expedite_cover_weeks)) \
            else float(r.expedite_cover_weeks)
        rule = PolicyRule(policy_id=str(r.policy_id), safety_stock_mult=float(r.safety_stock_mult),
                          order_size_mult=float(r.order_size_mult), review_weeks=int(r.review_weeks),
                          expedite_rule=str(r.expedite_rule), expedite_cover_weeks=cover,
                          allocation_rule=str(r.allocation_rule))
        if rule.policy_id in out:
            raise ValueError(f"{path.name}: duplicate policy_id {rule.policy_id}")
        out[rule.policy_id] = rule
    return out


def e4_policies(path: str | Path) -> list[str]:
    df = pd.read_excel(Path(path), sheet_name=SHEET)
    return [str(p) for p, flag in zip(df["policy_id"], df["in_e4"]) if str(flag).strip().lower() == "yes"]
