"""Load and validate the pilot dataset (master data + weekly transactions).

The CSV schemas below are the fixed data contract [GUIDE §3]. The loader checks
that every required file and column exists and that the master data is
internally consistent, and fails fast with a clear message otherwise.

`events_ground_truth.csv` is deliberately NOT part of the dataset object: it is
the answer key for validation and must never become a model input.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import pandas as pd


class DatasetError(ValueError):
    """Raised when the dataset violates the data contract."""


REQUIRED_TABLES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "mdm_skus": ("sku", "name", "type", "stage", "make_or_buy", "line_or_supplier",
                 "lead_time_wk", "safety_stock", "unit_cost"),
    "mdm_bom": ("parent_sku", "child_sku", "qty_per"),
    "mdm_lines": ("line", "role", "capacity_per_wk"),
    "mdm_suppliers": ("supplier", "supplies_name", "supplies_sku", "nominal_lt_wk", "order_cost"),
    "mdm_inventory_policy": ("sku", "policy", "safety_stock", "z", "service_target"),
    "tx_demand": ("week", "sku", "forecast", "actual"),
    "tx_inventory": ("week", "sku", "on_hand", "backlog"),
    "tx_pipeline": ("week", "sku", "in_transit_qty"),
    "tx_production": ("week", "sku", "line", "plan", "actual", "yield"),
    "tx_purchase_orders": ("week_placed", "sku", "supplier", "qty_ordered", "promised_week"),
    "tx_goods_receipts": ("week_received", "sku", "supplier", "qty_ordered", "qty_received",
                          "promised_week", "actual_week", "otif_flag"),
    "tx_capacity": ("week", "line", "nominal_capacity", "used"),
    "tx_prices": ("week", "commodity", "price"),
    "tx_freight": ("week", "scope", "freight_index", "fuel_index"),
    "tx_supplier_performance": ("week", "supplier", "availability", "otif"),
    "tx_yield": ("week", "sku", "yield"),
})

OPTIONAL_TABLES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "gnn_nodes": ("node_id", "node_type", "name", "stage"),
    "gnn_edges": ("src_node", "dst_node", "relation", "attr_qty"),
    "gnn_node_week_features": ("week", "node_id", "on_hand", "backlog", "in_transit",
                               "safety_stock", "lead_time", "unit_cost"),
    # Added by the synthetic generator (v2); absent from the original pilot dataset.
    "calendar": ("week", "week_start_date", "fiscal_year", "fiscal_quarter", "month"),
    "tx_allocation": ("week", "line", "sku", "requested", "allocated", "limiting_material", "started"),
    "tx_expedites": ("week", "sku", "supplier", "promised_week", "qty_ordered",
                     "old_arrival_week", "new_arrival_week", "cost"),
    "tx_ledger": ("week", "sku", "opening", "receipts", "produced", "consumed", "shipped", "closing"),
    "tx_backlog": ("week", "sku", "demand", "shipped", "shipped_from_backlog", "new_backlog",
                   "new_disposition", "released_lump", "cancelled", "open_due", "open_deferred",
                   "open_total"),
    "tx_production_orders": ("start_week", "sku", "line", "plan", "qty_good",
                             "planned_completion_week", "actual_completion_week"),
    "tx_backlog_opening": ("sku", "created_week", "qty", "disposition", "due_week", "cancel_week"),
    "tx_supply_plan": ("week_made", "target_week", "lag", "sku", "requirement", "planned_start",
                       "planned_receipts", "firm_receipts", "projected_balance"),
    "tx_supply_plan_lines": ("week_made", "target_week", "lag", "line", "planned_load", "planned_capacity",
                             "unmet_load"),
    "tx_sop_cycles": ("cycle_week", "sku", "unconstrained", "consensus", "shortfall_before",
                      "shortfall_after", "trimmed", "raised", "decisions"),
    "tx_sop_decisions": ("cycle_week", "lever", "target", "quantity", "first_week", "last_week", "cost",
                         "reason"),
    "tx_consensus_snapshots": ("week_made", "target_week", "lag", "sku", "unconstrained", "consensus"),
    "tx_supplier_quotes": ("week", "supplier", "quoted_lt_wk"),
    "tx_forecast_snapshots": ("week_made", "target_week", "lag", "sku", "forecast"),
    "tx_safety_stock": ("week", "sku", "sigma", "protection_weeks", "z", "base", "boost", "safety_stock",
                        "review_week"),
})

GROUND_TRUTH_TABLE = "events_ground_truth"
GROUND_TRUTH_COLUMNS = ("week_start", "week_end", "type", "description")

# Columns read as strings (identifiers / categories), never as numbers.
_STRING_COLUMNS = frozenset({
    "sku", "name", "type", "stage", "make_or_buy", "line_or_supplier", "parent_sku",
    "child_sku", "line", "role", "supplier", "supplies_name", "supplies_sku", "policy",
    "commodity", "scope", "node_id", "node_type", "src_node", "dst_node", "relation",
    "description", "po_id", "limiting_material", "new_disposition", "disposition", "lever", "target", "reason", "source", "week_start_date",
    "fiscal_year", "fiscal_quarter",
})

# Event logs that are legitimately empty for some datasets (no open backlog at the start,
# no expedites in the history).
_MAY_BE_EMPTY = frozenset({"tx_backlog_opening", "tx_expedites", "tx_sop_decisions"})

# Quantity columns that may never be negative.
_NON_NEGATIVE = {
    "tx_demand": ("forecast", "actual"),
    "tx_inventory": ("on_hand", "backlog"),
    "tx_pipeline": ("in_transit_qty",),
    "tx_production": ("plan", "actual"),
    "tx_purchase_orders": ("qty_ordered",),
    "tx_goods_receipts": ("qty_ordered", "qty_received"),
    "tx_capacity": ("nominal_capacity", "used"),
    "mdm_bom": ("qty_per",),
    "mdm_lines": ("capacity_per_wk",),
}

# (table, key columns) that must be unique.
_UNIQUE_KEYS = (
    ("mdm_skus", ("sku",)),
    ("mdm_lines", ("line",)),
    ("mdm_suppliers", ("supplier", "supplies_sku")),   # one row per part supplied
    ("mdm_bom", ("parent_sku", "child_sku")),
    ("tx_demand", ("week", "sku")),
    ("tx_inventory", ("week", "sku")),
    ("tx_pipeline", ("week", "sku")),
    ("tx_capacity", ("week", "line")),
    ("tx_supplier_performance", ("week", "supplier")),
)


@dataclass(frozen=True)
class PilotDataset:
    """Read-only bundle of validated tables. Do not mutate the frames."""

    root: Path
    tables: Mapping[str, pd.DataFrame]

    def has(self, name: str) -> bool:
        return name in self.tables

    def table(self, name: str) -> pd.DataFrame:
        if name not in self.tables:
            raise DatasetError(f"Table '{name}' is not loaded from {self.root}")
        return self.tables[name]

    @property
    def weeks(self) -> tuple[int, ...]:
        return tuple(sorted(int(w) for w in self.table("tx_inventory")["week"].unique()))


def load_dataset(root: str | Path) -> PilotDataset:
    """Load every required table (and any optional GNN tables) from `root`."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"Dataset folder not found: {root}")
    tables = {name: _read_table(root, name, cols) for name, cols in REQUIRED_TABLES.items()}
    for name, cols in OPTIONAL_TABLES.items():
        if (root / f"{name}.csv").exists():
            tables[name] = _read_table(root, name, cols)
    _validate(tables)
    return PilotDataset(root=root, tables=MappingProxyType(tables))


def load_ground_truth(root: str | Path) -> pd.DataFrame:
    """Planted-event answer key. For evaluation only, never a model feature."""
    return _read_table(Path(root), GROUND_TRUTH_TABLE, GROUND_TRUTH_COLUMNS)


def _read_table(root: Path, name: str, columns: tuple[str, ...]) -> pd.DataFrame:
    path = root / f"{name}.csv"
    if not path.exists():
        raise DatasetError(f"Missing required file {path.name} in {root}")
    try:
        header = pd.read_csv(path, nrows=0).columns
        dtypes = {c: str for c in header if c in _STRING_COLUMNS}
        df = pd.read_csv(path, dtype=dtypes)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DatasetError(f"Could not parse {path.name}: {exc}") from exc
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DatasetError(f"{path.name} is missing column(s) {missing}; found {list(df.columns)}")
    if df.empty and name not in _MAY_BE_EMPTY:
        raise DatasetError(f"{path.name} has no rows")
    return df


def _validate(tables: Mapping[str, pd.DataFrame]) -> None:
    _check_unique_keys(tables)
    _check_non_negative(tables)
    _check_master_data(tables)
    _check_transaction_refs(tables)


def _check_unique_keys(tables: Mapping[str, pd.DataFrame]) -> None:
    for name, keys in _UNIQUE_KEYS:
        dup = tables[name].duplicated(list(keys))
        if dup.any():
            sample = tables[name].loc[dup, list(keys)].head(3).to_dict("records")
            raise DatasetError(f"{name}.csv has duplicate {list(keys)} rows, e.g. {sample}")


def _check_non_negative(tables: Mapping[str, pd.DataFrame]) -> None:
    for name, cols in _NON_NEGATIVE.items():
        for col in cols:
            series = pd.to_numeric(tables[name][col], errors="coerce")
            if series.isna().any():
                raise DatasetError(f"{name}.csv column '{col}' has missing or non-numeric values")
            if (series < 0).any():
                raise DatasetError(f"{name}.csv column '{col}' has negative values")


def _check_master_data(tables: Mapping[str, pd.DataFrame]) -> None:
    skus = tables["mdm_skus"]
    known = set(skus["sku"])
    bom = tables["mdm_bom"]
    unknown_bom = (set(bom["parent_sku"]) | set(bom["child_sku"])) - known
    if unknown_bom:
        raise DatasetError(f"mdm_bom.csv references unknown SKU(s) {sorted(unknown_bom)}")
    lines = set(tables["mdm_lines"]["line"])
    suppliers = set(tables["mdm_suppliers"]["supplier"])
    for row in skus.itertuples(index=False):
        if row.make_or_buy not in ("make", "buy"):
            raise DatasetError(f"SKU {row.sku}: make_or_buy must be 'make' or 'buy', got {row.make_or_buy!r}")
        pool = lines if row.make_or_buy == "make" else suppliers
        if row.line_or_supplier not in pool:
            raise DatasetError(f"SKU {row.sku}: {row.make_or_buy} source {row.line_or_supplier!r} not in master data")
    supplied = set(tables["mdm_suppliers"]["supplies_sku"]) - {"-"}
    if supplied - known:
        raise DatasetError(f"mdm_suppliers.csv supplies unknown SKU(s) {sorted(supplied - known)}")


def _check_transaction_refs(tables: Mapping[str, pd.DataFrame]) -> None:
    known = set(tables["mdm_skus"]["sku"])
    for name in ("tx_demand", "tx_inventory", "tx_pipeline", "tx_production",
                 "tx_purchase_orders", "tx_goods_receipts", "tx_yield"):
        unknown = set(tables[name]["sku"]) - known
        if unknown:
            raise DatasetError(f"{name}.csv references unknown SKU(s) {sorted(unknown)}")
    lines = set(tables["mdm_lines"]["line"])
    for name in ("tx_production", "tx_capacity"):
        unknown = set(tables[name]["line"]) - lines
        if unknown:
            raise DatasetError(f"{name}.csv references unknown line(s) {sorted(unknown)}")
