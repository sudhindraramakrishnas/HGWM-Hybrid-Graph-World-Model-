"""All KPI families for one dataset: weekly tables + summaries by entity and fiscal period.

Works on the v2 synthetic seeds and on the old pilot data (files the pilot lacks
— ledger, backlog, allocation, expedites, calendar — are optional).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.kpi.common import KpiSettings
from hgwm.kpi.demand import demand_summary, demand_weekly
from hgwm.kpi.inventory import inventory_summary, inventory_weekly
from hgwm.kpi.plans import plan_stability, plans_summary, plans_weekly, sop_summary
from hgwm.kpi.production import line_summary, line_weekly, production_summary, production_weekly
from hgwm.kpi.service import service_summary, service_weekly
from hgwm.kpi.supply import supplier_summary, supplier_weekly

PERIOD_LEVELS = {"total": [], "year": ["fiscal_year"], "quarter": ["fiscal_year", "fiscal_quarter"]}

# family -> (entity column, summary function)
_FAMILIES: Mapping[str, tuple[str, Callable]] = MappingProxyType({
    "demand": ("sku", demand_summary),
    "inventory": ("sku", inventory_summary),
    "production": ("sku", production_summary),
    "line": ("line", line_summary),
    "supplier": ("supplier", supplier_summary),
    "service": ("sku", service_summary),
})


@dataclass(frozen=True)
class KpiReport:
    weekly: Mapping[str, pd.DataFrame]       # family -> weekly table
    summary: Mapping[str, pd.DataFrame]      # "<family>_<level>" -> summary table


def compute_kpis(ds: PilotDataset, settings: KpiSettings = KpiSettings()) -> KpiReport:
    weekly = {
        "demand": demand_weekly(ds),
        "inventory": inventory_weekly(ds, settings),
        "production": production_weekly(ds),
        "line": line_weekly(ds, settings),
        "supplier": supplier_weekly(ds),
        "service": service_weekly(ds),
    }
    summary = {}
    for family, (entity, fn) in _FAMILIES.items():
        for level, period in PERIOD_LEVELS.items():
            summary[f"{family}_{level}"] = fn(weekly[family], [entity, *period])
    plans = plans_weekly(ds)
    if not plans.empty:                    # data with a supply plan of record + S&OP (Phase 0d)
        weekly["plans"] = plans
        summary["plans_total"] = plans_summary(plans, ["sku"])
        summary["plans_year"] = plans_summary(plans, ["sku", "fiscal_year"])
        summary["plan_stability"] = plan_stability(ds)
        summary["sop_levers"] = sop_summary(ds)
    return KpiReport(weekly=MappingProxyType(weekly), summary=MappingProxyType(summary))


def save_kpis(report: KpiReport, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for family, df in report.weekly.items():
        df.to_parquet(out / f"weekly_{family}.parquet", index=False)
    for name, df in report.summary.items():
        df.to_csv(out / f"summary_{name}.csv", index=False, float_format="%.4f")


def headline(report: KpiReport) -> dict[str, float]:
    """A few whole-history numbers for a one-line summary."""
    d = report.summary["demand_total"].set_index("sku")
    s = report.summary["service_total"]
    sup = report.summary["supplier_total"]
    line = report.summary["line_total"].set_index("line")
    inv = report.weekly["inventory"]
    out = {f"accuracy_{k}": float(v) for k, v in d["forecast_accuracy"].items()}
    out |= {f"bias_{k}": float(v) for k, v in d["forecast_bias"].items()}
    out["fill_rate"] = float(1 - (s["demand"] * (1 - s["fill_rate"])).sum() / s["demand"].sum())
    out["otif"] = float((sup["otif_rate"] * sup["orders_received"]).sum() / sup["orders_received"].sum())
    out["excess_share"] = float(inv["excess_qty"].gt(0).mean())
    out |= {f"peak_util_{k}": float(v) for k, v in line["peak_utilization"].items()}
    return out
