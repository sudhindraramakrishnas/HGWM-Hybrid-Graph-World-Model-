"""The cost J of a 13-week run, the same function for the generator and every world model.

Per item-week (records from hgwm.datagen.policy_run / hgwm.policy.planner):
  holding      on hand x unit cost x holding rate / 52
  ordering     orders placed x the supplier's order cost
  expediting   5% of the order value + 500 per expedite (the generator's expedite cost)
  backlog      open backlog x unit cost x backlog rate (per unit-week; default 5%)
  lost sales   cancelled units x unit cost x lost-sale rate (default 150%: above the unit cost,
               Sreedath 17 Dec)
  overtime     overtime units in force x cost per unit, from the line-week records (the logged S&OP
               sets it, so it is the same for every policy and both sides: it moves value error,
               not ranks)
Left out: purchase spend, and with it the end-of-horizon credit for stock and open orders
(Sreedath, 17 Dec; open question to him). Valued at cost, purchases - end value = parts used -
start value, so the pair would add the value of parts used, which is lower for a policy that
builds less. As it stands, parts left over cost their holding only.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PARTS = ("holding", "ordering", "expediting", "backlog", "lost_sales", "overtime")


@dataclass(frozen=True)
class CostConfig:
    holding_rate_per_year: float
    backlog_rate_per_week: float = 0.05
    lost_sale_rate: float = 1.5
    overtime_cost_per_unit: float = 0.0

    def __post_init__(self) -> None:
        if min(self.holding_rate_per_year, self.backlog_rate_per_week, self.lost_sale_rate,
               self.overtime_cost_per_unit) < 0:
            raise ValueError("cost rates must be non-negative")


def item_prices(gen_cfg) -> pd.DataFrame:
    """sku -> unit_cost, order_cost (0 for made items)."""
    net = gen_cfg.network
    rows = []
    for sku, spec in net.skus.items():
        order = net.suppliers[spec.source].order_cost if spec.make_or_buy == "buy" else 0.0
        rows.append({"sku": sku, "unit_cost": float(spec.unit_cost), "order_cost": float(order)})
    return pd.DataFrame(rows).set_index("sku")


def cost_parts(records: pd.DataFrame, prices: pd.DataFrame, cc: CostConfig) -> pd.DataFrame:
    """The records with one column per cost part and J (per item-week)."""
    df = records.join(prices, on="sku")
    if df["unit_cost"].isna().any():
        raise ValueError(f"no price for {sorted(df.loc[df['unit_cost'].isna(), 'sku'].unique())}")
    return df.assign(
        holding=df["on_hand"].clip(lower=0) * df["unit_cost"] * cc.holding_rate_per_year / 52.0,
        ordering=df["n_orders"] * df["order_cost"],
        expediting=df["expedite_cost"],
        backlog=df["backlog"] * df["unit_cost"] * cc.backlog_rate_per_week,
        lost_sales=df["cancelled"] * df["unit_cost"] * cc.lost_sale_rate,
        overtime=0.0,
    ).assign(J=lambda d: d[list(PARTS)].sum(axis=1))


def overtime_cost(overtime: pd.DataFrame | None, cc: CostConfig) -> float:
    """Line-week records (overtime_units) -> cost of the run."""
    if overtime is None or overtime.empty:
        return 0.0
    return float(overtime["overtime_units"].sum()) * cc.overtime_cost_per_unit


def total_cost(records: pd.DataFrame, prices: pd.DataFrame, cc: CostConfig, by=("path",),
               overtime: pd.DataFrame | None = None) -> pd.DataFrame:
    """J and its parts summed over the weeks and items, per group (e.g. per path). `overtime`:
    the run's line-week overtime records, charged once to every group."""
    by = [c for c in by if c in records.columns]
    parts = cost_parts(records, prices, cc)
    cols = list(PARTS) + ["J"]
    out = parts[cols].sum().to_frame().T if not by else parts.groupby(by)[cols].sum().reset_index()
    ot = overtime_cost(overtime, cc)
    return out.assign(overtime=out["overtime"] + ot, J=out["J"] + ot)
