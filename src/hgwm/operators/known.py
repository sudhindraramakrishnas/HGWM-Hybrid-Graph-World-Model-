"""What a planner knows at the start of week k (Phase 6E, test A; decisions DA1, DA2).

Supplier record (DA1) - replaces the generator's hidden OTIF / availability. For each
supplier, from the orders it delivered in the last W weeks (W = 4 and 13), at the close of
week k-1:
  on_time   share of those orders delivered on time and in full
  fill      units received / units ordered
  late      mean weeks delivered after the promised week (negative = early)
If no order arrived in the last 4 weeks the 13-week values are used; if none in 13 weeks,
the neutral record (1, 1, 0). The same numbers are computed from the history tables
(training) and from a rollout's order book (rollouts); a test checks they agree.

Known capacity (DA2) - what last week's plan expected for week k: the plan-of-record line
capacity made at k-1 for k (announced outages and S&OP overtime included; an unplanned
breakdown only from the week after it starts). The bookkeeping and the history labels keep
the real capacity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from hgwm.data.loader import PilotDataset
from hgwm.data.orders import match_orders

RECORD_WINDOWS = (4, 13)
RECORD_STATS = ("on_time", "fill", "late")
RECORD_FEATURES = tuple(f"{s}_{w}w" for w in RECORD_WINDOWS for s in RECORD_STATS)
NEUTRAL_RECORD = (1.0, 1.0, 0.0)


# --------------------------------------------------------------------------- supplier record

def receipts_table(ds: PilotDataset) -> pd.DataFrame:
    """Delivered purchase orders: supplier, week_received, ordered, received, promised, on_time."""
    o = match_orders(ds).dropna(subset=["week_received"])
    return pd.DataFrame({"supplier": o["supplier"].to_numpy(), "week_received": o["week_received"].astype(int),
                         "ordered": o["qty_ordered"].astype(float), "received": o["qty_received"].astype(float),
                         "promised": o["promised_week"].astype(float), "on_time": o["otif_flag"].astype(float)})


def supplier_record_table(receipts: pd.DataFrame, suppliers, weeks) -> pd.DataFrame:
    """Record at the CLOSE of each week: one row per (week, supplier) with RECORD_FEATURES."""
    rows = []
    for sup in suppliers:
        r = receipts[receipts["supplier"] == sup]
        wk, ordered, received = r["week_received"].to_numpy(), r["ordered"].to_numpy(), r["received"].to_numpy()
        late, on_time = (r["week_received"] - r["promised"]).to_numpy(float), r["on_time"].to_numpy()
        for w in weeks:
            stats = {}
            for window in RECORD_WINDOWS:
                m = (wk > w - window) & (wk <= w)
                stats[window] = ((float(on_time[m].mean()), float(received[m].sum() / ordered[m].sum()),
                                  float(late[m].mean())) if m.any() else None)
            rows.append((int(w), sup, *_with_fallback(stats)))
    return pd.DataFrame(rows, columns=["week", "supplier", *RECORD_FEATURES])


def _with_fallback(stats: dict) -> tuple[float, ...]:
    long_ = stats[RECORD_WINDOWS[1]] or NEUTRAL_RECORD
    short = stats[RECORD_WINDOWS[0]] or long_
    return (*short, *long_)


def supplier_record_book(book, week: int, supplier_matrix: Tensor, po_rows: Tensor) -> Tensor:
    """RECORD_FEATURES per supplier [..., n_sup, 6] at the close of `week`, from an OrderBook
    (rows `po_rows` are purchase orders; `supplier_matrix` [N, n_sup] maps SKU -> supplier)."""
    sm = supplier_matrix.to(book.qty.dtype)
    parts = []
    for window in RECORD_WINDOWS:
        got = book.exists & po_rows.unsqueeze(-1) & (book.arrival > week - window) & (book.arrival <= week)
        zero = torch.zeros_like(book.qty)

        def per_supplier(v: Tensor) -> Tensor:
            return torch.where(got, v, zero).sum(-1) @ sm
        n = per_supplier(torch.ones_like(book.qty))
        hits = per_supplier(((book.arrival <= book.promised) & (book.delivered >= book.qty - 1e-9)).to(book.qty.dtype))
        received, ordered = per_supplier(book.delivered), per_supplier(book.qty)
        late = per_supplier(book.arrival - book.promised)
        has = n > 0
        stats = torch.stack([hits / n.clamp_min(1), received / ordered.clamp_min(1e-9), late / n.clamp_min(1)], -1)
        parts.append((has, stats))
    neutral = torch.tensor(NEUTRAL_RECORD, dtype=book.qty.dtype)
    (has_s, short), (has_l, long_) = parts
    long_ = torch.where(has_l.unsqueeze(-1), long_, neutral)
    short = torch.where(has_s.unsqueeze(-1), short, long_)
    return torch.cat([short, long_], dim=-1)


# --------------------------------------------------------------------------- known capacity

def known_capacity_table(ds: PilotDataset) -> pd.DataFrame:
    """week, line, known_capacity, known_outage_share (same formula as the ETL's outage_share)."""
    cap = ds.table("tx_capacity")
    if "overtime_capacity" not in cap.columns:
        cap = cap.assign(overtime_capacity=0)
    plan = ds.table("tx_supply_plan_lines") if ds.has("tx_supply_plan_lines") else None
    out = cap[["week", "line", "nominal_capacity", "available_capacity", "overtime_capacity"]].copy()
    if plan is not None:
        p = plan[plan["lag"] == 1][["target_week", "line", "planned_capacity"]].rename(columns={"target_week": "week"})
        out = out.merge(p, on=["week", "line"], how="left")
    else:
        out["planned_capacity"] = np.nan
    out["known_capacity"] = out["planned_capacity"].fillna(out["available_capacity"]).astype(float)
    nominal = out["nominal_capacity"].astype(float)
    out["known_outage_share"] = np.where(
        nominal > 0, (1 - (out["known_capacity"] - out["overtime_capacity"]) / nominal.where(nominal > 0, 1.0)).clip(lower=0.0),
        0.0)
    return out[["week", "line", "known_capacity", "known_outage_share"]].reset_index(drop=True)


@dataclass(frozen=True)
class KnownTables:
    """A dataset's known-at-the-start inputs: supplier records and planned capacity."""
    record: pd.DataFrame        # week (close), supplier, RECORD_FEATURES
    capacity: pd.DataFrame      # week, line, known_capacity, known_outage_share

    @staticmethod
    def from_dataset(ds: PilotDataset) -> "KnownTables":
        suppliers = ds.table("mdm_suppliers")["supplier"].drop_duplicates().tolist()
        weeks = range(min(ds.weeks) - 1, max(ds.weeks) + 1)
        return KnownTables(supplier_record_table(receipts_table(ds), suppliers, weeks), known_capacity_table(ds))

    def record_at(self, week: int, supplier: str) -> np.ndarray:
        """The supplier's record at the close of `week`."""
        r = self.record[(self.record["week"] == week) & (self.record["supplier"] == supplier)]
        if r.empty:
            raise KeyError(f"no supplier record for {supplier} at week {week}")
        return r[list(RECORD_FEATURES)].to_numpy(float)[0]

    def capacity_at(self, week: int, lines) -> tuple[Tensor, Tensor]:
        """(known capacity, known outage share) [R] for week `week`, in `lines` order."""
        c = self.capacity[self.capacity["week"] == week].set_index("line")
        missing = [ln for ln in lines if ln not in c.index]
        if missing:
            raise KeyError(f"no known capacity for {missing} in week {week}")
        return (torch.tensor([float(c.at[ln, "known_capacity"]) for ln in lines], dtype=torch.float64),
                torch.tensor([float(c.at[ln, "known_outage_share"]) for ln in lines], dtype=torch.float64))


# --------------------------------------------------------------------------- encoder input (test E)

def with_supplier_record(tensors, known: KnownTables, prefix: str):
    """Graph tensors whose supplier nodes also carry RECORD_FEATURES (close of each week), so the
    record reaches the operators through z only (Phase 6E test E). `prefix` = supplier node-id prefix."""
    from dataclasses import replace as _replace
    from types import MappingProxyType

    from hgwm.graph.schema import SUP
    keys = [n[len(prefix):] for n in tensors.node_ids[SUP]]
    rec = known.record.set_index(["week", "supplier"])[list(RECORD_FEATURES)]
    extra = np.stack([rec.loc[[(int(w), k) for k in keys]].to_numpy(float) for w in tensors.weeks])
    x = dict(tensors.x)
    x[SUP] = np.concatenate([np.asarray(x[SUP], dtype=np.float64), extra], axis=-1).astype(np.asarray(x[SUP]).dtype)
    names = dict(tensors.feature_names)
    names[SUP] = tuple(names[SUP]) + RECORD_FEATURES
    return _replace(tensors, x=MappingProxyType(x), feature_names=MappingProxyType(names))
