"""Simulation logs -> the dataset tables (same schema as the pilot dataset).

Existing files keep their exact columns. Extra files add information the old
dataset lacked: calendar, tx_allocation, tx_expedites, tx_ledger.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from hgwm.datagen.calendar import Timeline, calendar_rows
from hgwm.datagen.config import GeneratorConfig
from hgwm.datagen.events import Event
from hgwm.datagen.exogenous import Exogenous
from hgwm.datagen.simulate import SimResult

COLUMNS = {
    "tx_demand": ["week", "sku", "forecast", "actual"],
    "tx_inventory": ["week", "sku", "on_hand", "backlog"],
    "tx_pipeline": ["week", "sku", "in_transit_qty"],
    "tx_production": ["week", "sku", "line", "plan", "actual", "yield"],
    "tx_purchase_orders": ["week_placed", "sku", "supplier", "qty_ordered", "promised_week", "po_id"],
    "tx_goods_receipts": ["week_received", "sku", "supplier", "qty_ordered", "qty_received",
                          "promised_week", "actual_week", "otif_flag", "po_id"],
    "tx_capacity": ["week", "line", "nominal_capacity", "used", "available_capacity", "overtime_capacity"],
    "tx_yield": ["week", "sku", "yield"],
    "tx_allocation": ["week", "line", "sku", "requested", "allocated", "limiting_material", "started"],
    "tx_backlog": ["week", "sku", "demand", "shipped", "shipped_from_backlog", "new_backlog",
                   "new_disposition", "released_lump", "cancelled", "open_due", "open_deferred",
                   "open_total"],
    "tx_production_orders": ["start_week", "sku", "line", "plan", "qty_good",
                             "planned_completion_week", "actual_completion_week"],
    "tx_backlog_opening": ["sku", "created_week", "qty", "disposition", "due_week", "cancel_week"],
    "tx_supply_plan": ["week_made", "target_week", "lag", "sku", "requirement", "planned_start",
                       "planned_receipts", "firm_receipts", "projected_balance"],
    "tx_supply_plan_lines": ["week_made", "target_week", "lag", "line", "planned_load", "planned_capacity",
                             "unmet_load"],
    "tx_sop_cycles": ["cycle_week", "sku", "unconstrained", "consensus", "shortfall_before",
                      "shortfall_after", "trimmed", "raised", "decisions"],
    "tx_sop_decisions": ["cycle_week", "lever", "target", "quantity", "first_week", "last_week", "cost",
                         "reason"],
    "tx_consensus_snapshots": ["week_made", "target_week", "lag", "sku", "unconstrained", "consensus"],
    "tx_expedites": ["week", "sku", "supplier", "promised_week", "qty_ordered",
                     "old_arrival_week", "new_arrival_week", "cost", "po_id", "source"],
    "tx_ledger": ["week", "sku", "opening", "receipts", "produced", "consumed", "shipped", "closing"],
    "tx_safety_stock": ["week", "sku", "sigma", "protection_weeks", "z", "base", "boost", "safety_stock",
                        "review_week", "boost_until"],
    "gnn_node_week_features": ["week", "node_id", "type", "stage", "on_hand", "backlog", "in_transit",
                               "forecast", "demand_actual", "safety_stock", "lead_time", "unit_cost"],
}
_LOG_TO_TABLE = {
    "demand": "tx_demand", "inventory": "tx_inventory", "pipeline": "tx_pipeline",
    "production": "tx_production", "purchase_orders": "tx_purchase_orders",
    "receipts": "tx_goods_receipts", "capacity": "tx_capacity", "yield": "tx_yield",
    "allocation": "tx_allocation", "expedites": "tx_expedites", "ledger": "tx_ledger",
    "node_week": "gnn_node_week_features", "backlog": "tx_backlog", "safety_stock": "tx_safety_stock",
    "production_orders": "tx_production_orders", "backlog_opening": "tx_backlog_opening",
    "supply_plan": "tx_supply_plan", "supply_plan_lines": "tx_supply_plan_lines",
    "sop_cycles": "tx_sop_cycles", "sop_decisions": "tx_sop_decisions", "consensus": "tx_consensus_snapshots",
}
_SORT = {"tx_purchase_orders": ["week_placed", "sku"], "tx_goods_receipts": ["week_received", "sku"],
         "tx_production_orders": ["start_week", "sku"],
         "tx_backlog_opening": ["sku", "created_week"],
         "tx_supply_plan": ["week_made", "target_week", "sku"],
         "tx_supply_plan_lines": ["week_made", "target_week", "line"],
         "tx_sop_cycles": ["cycle_week", "sku"], "tx_sop_decisions": ["cycle_week", "lever", "target"],
         "tx_consensus_snapshots": ["week_made", "target_week", "sku"],
         "tx_expedites": ["week", "sku"]}


def build_tables(cfg: GeneratorConfig, tl: Timeline, exo: Exogenous, events: tuple[Event, ...],
                 result: SimResult, misc_lt: Mapping[str, int]) -> dict[str, pd.DataFrame]:
    tables = {}
    for log_name, table in _LOG_TO_TABLE.items():
        df = pd.DataFrame(result.logs.get(log_name, []), columns=COLUMNS[table])
        sort = _SORT.get(table, [c for c in ("week", "sku", "line", "node_id") if c in df.columns])
        tables[table] = df.sort_values(sort, kind="stable").reset_index(drop=True)
    tables.update(_exogenous_tables(cfg, tl, exo))
    tables.update(_master_tables(cfg, result.initial_safety_stock, misc_lt))
    tables.update(_graph_tables(cfg))
    tables["events_ground_truth"] = pd.DataFrame(
        [(e.week_start, e.week_end, e.type, e.description) for e in events],
        columns=["week_start", "week_end", "type", "description"])
    tables["calendar"] = pd.DataFrame(calendar_rows(tl), columns=[
        "week", "week_start_date", "fiscal_year", "fiscal_quarter", "month"])
    if exo.subtier_episodes:                     # Phase 6E test C (analysis only, not a model input)
        cols = ["week_start", "week_end", "supplier", "otif"]
        if len(exo.subtier_episodes[0]) == 5:     # data v3: the sub-supplier behind each episode
            cols = cols + ["source"]
        tables["diagnostics_subtier"] = pd.DataFrame(list(exo.subtier_episodes), columns=cols)
    return tables


def write_tables(tables: Mapping[str, pd.DataFrame], manifest: Mapping, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- helpers

def _logged(tl: Timeline) -> tuple[np.ndarray, np.ndarray]:
    mask = tl.ts >= 1
    return tl.ts[mask], mask


def _exogenous_tables(cfg: GeneratorConfig, tl: Timeline, exo: Exogenous) -> dict[str, pd.DataFrame]:
    weeks, mask = _logged(tl)
    prices = [(int(w), c, float(exo.prices[c][mask][k]))
              for k, w in enumerate(weeks) for c in cfg.prices.commodities]
    freight = [(int(w), "all_lanes", float(exo.freight_index[mask][k]), float(exo.fuel_index[mask][k]))
               for k, w in enumerate(weeks)]
    perf = [(int(w), s, round(float(exo.availability[s][mask][k]), 2), round(float(exo.otif[s][mask][k]), 2))
            for k, w in enumerate(weeks) for s in cfg.network.supplier_names()]
    quotes = [(int(w), s, int(exo.quoted_lt[s][mask][k]))
              for k, w in enumerate(weeks) for s in cfg.network.supplier_names()]
    return {
        "tx_prices": pd.DataFrame(prices, columns=["week", "commodity", "price"]),
        "tx_freight": pd.DataFrame(freight, columns=["week", "scope", "freight_index", "fuel_index"]),
        "tx_supplier_performance": pd.DataFrame(perf, columns=["week", "supplier", "availability", "otif"]),
        "tx_supplier_quotes": pd.DataFrame(quotes, columns=["week", "supplier", "quoted_lt_wk"]),
        "tx_forecast_snapshots": _forecast_snapshots(cfg, tl, exo),
    }


def _forecast_snapshots(cfg: GeneratorConfig, tl: Timeline, exo: Exogenous) -> pd.DataFrame:
    """Forecasts made at the end of week m (m >= 0) for weeks m+1..m+H inside the history."""
    ts, rows = tl.ts, []
    horizon = exo.forecasts.horizon
    for sku in cfg.network.finished:
        snaps = exo.forecasts.snapshots[sku]
        for i, made in enumerate(ts):
            if made < 0:
                continue
            for h in range(1, horizon + 1):
                target = int(made) + h
                if 1 <= target <= cfg.run.weeks:
                    rows.append((int(made), target, h, sku, int(snaps[i, h - 1])))
    return pd.DataFrame(rows, columns=["week_made", "target_week", "lag", "sku", "forecast"])


def _policy_name(spec) -> str:
    if spec.make_or_buy == "buy":
        return "Min-max (s,S)"
    return "Make-to-stock (s,S)" if spec.type == "finished" else "Make-to-stock buffer (s,S)"


def _master_tables(cfg: GeneratorConfig, ss: Mapping[str, int],
                   misc_lt: Mapping[str, int]) -> dict[str, pd.DataFrame]:
    net, inv = cfg.network, cfg.inventory
    skus = pd.DataFrame([(s, v.name, v.type, v.stage, v.make_or_buy, v.source, v.lead_time_wk,
                          ss[s], v.unit_cost) for s, v in net.skus.items()],
                        columns=["sku", "name", "type", "stage", "make_or_buy", "line_or_supplier",
                                 "lead_time_wk", "safety_stock", "unit_cost"])
    suppliers = [(k, v.name, part, v.nominal_lt_wk, v.order_cost)                 # one row per part
                 for k, v in net.suppliers.items() for part in (v.parts or ("-",))]
    m = net.misc_suppliers
    suppliers += [(name, f"Misc part {name[1:]}", "-", lt, m.order_cost) for name, lt in misc_lt.items()]
    return {
        "mdm_skus": skus,
        "mdm_bom": pd.DataFrame(list(net.bom), columns=["parent_sku", "child_sku", "qty_per"]),
        "mdm_lines": pd.DataFrame([(k, v.role, v.capacity_per_wk) for k, v in net.lines.items()],
                                  columns=["line", "role", "capacity_per_wk"]),
        "mdm_suppliers": pd.DataFrame(suppliers, columns=["supplier", "supplies_name", "supplies_sku",
                                                          "nominal_lt_wk", "order_cost"]),
        "mdm_inventory_policy": pd.DataFrame(
            [(s, _policy_name(v), ss[s], inv.z, inv.service_target) for s, v in net.skus.items()],
            columns=["sku", "policy", "safety_stock", "z", "service_target"]),
    }


def _graph_tables(cfg: GeneratorConfig) -> dict[str, pd.DataFrame]:
    net = cfg.network
    linked = [k for k, v in net.suppliers.items() if any(p in net.skus for p in v.parts)]
    nodes = [(f"ns_{s}", "ns", v.name, v.stage) for s, v in net.skus.items()]
    nodes += [(f"res_{k}", "res", v.role, "resource") for k, v in net.lines.items()]
    nodes += [(f"sup_{k}", "sup", net.suppliers[k].name, "supplier") for k in linked]
    nodes += [(f"dem_{s}", "dem", f"Demand {s}", "demand") for s in net.finished]
    edges = [(f"ns_{c}", f"ns_{p}", "component_of", q) for p, c, q in net.bom]
    edges += [(f"ns_{s}", f"res_{v.source}", "consumes", 1) for s, v in net.skus.items()
              if v.make_or_buy == "make"]
    edges += [(f"sup_{k}", f"ns_{p}", "supplies", 1) for k in linked for p in net.suppliers[k].parts]
    edges += [(f"ns_{s}", f"dem_{s}", "serves", 1) for s in net.finished]
    return {
        "gnn_nodes": pd.DataFrame(nodes, columns=["node_id", "node_type", "name", "stage"]),
        "gnn_edges": pd.DataFrame(edges, columns=["src_node", "dst_node", "relation", "attr_qty"]),
    }
