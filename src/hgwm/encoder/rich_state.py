"""Phase 6F.1: a richer state for the world encoder — plans in force, decisions and recent history.

Every column describes the CLOSE of state week w (known when week w+1 is planned):

  items (ns)
    por_start_l{1..4}, por_firm_l{1..4}, por_req_l{1..4}
                       the plan of record published at the close of w for weeks w+1..w+4
                       (planned starts, firm receipts, requirement = consensus for pumps / MRP for parts)
    backlog_due, backlog_deferred      open backlog due now vs deferred to the quarter-end lump
    overdue_po_qty                     open purchase-order quantity past its promise
    next_promise_wk                    weeks until the next open order is promised (8 = none)
    priority_boost                     1 while an S&OP "reallocate" favours the item in week w+1
    hist_use_l{1..8}                   demand (pumps) or consumption (parts) in weeks w, w-1, ...
    hist_supply_l{1..8}                receipts + good output
    hist_short_l{1..8}                 pumps: backlog added; made parts: plan cut by materials /
                                       capacity; bought parts: quantity that arrived late
  lines (res)
    plan_cap_l{1..4}, plan_load_l{1..4}  planned capacity and planned load, weeks w+1..w+4
    hist_util_l{1..8}, hist_outage_l{1..8}
  suppliers (sup)
    hist_recv_l{1..8}, hist_late_l{1..8}, hist_shortrecv_l{1..8}   orders received / late / short
    + the 4 / 13-week delivery record (hgwm.operators.known.RECORD_FEATURES)

Weeks before the first week count as 0. Nothing here uses a value from after the close of w.
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.graph.schema import NS, RES, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.known import RECORD_FEATURES, KnownTables

POR_LAGS = 4
HISTORY = 8
NO_PROMISE = 8

NS_POR = tuple(f"por_{k}_l{j}" for k in ("start", "firm", "req") for j in range(1, POR_LAGS + 1))
NS_NOW = ("backlog_due", "backlog_deferred", "overdue_po_qty", "next_promise_wk", "priority_boost")
NS_HIST = tuple(f"hist_{k}_l{j}" for k in ("use", "supply", "short") for j in range(1, HISTORY + 1))
RES_PLAN = tuple(f"plan_{k}_l{j}" for k in ("cap", "load") for j in range(1, POR_LAGS + 1))
RES_HIST = tuple(f"hist_{k}_l{j}" for k in ("util", "outage") for j in range(1, HISTORY + 1))
SUP_HIST = tuple(f"hist_{k}_l{j}" for k in ("recv", "late", "shortrecv") for j in range(1, HISTORY + 1))
RICH_COLUMNS = {NS: NS_POR + NS_NOW + NS_HIST, RES: RES_PLAN + RES_HIST, SUP: SUP_HIST + RECORD_FEATURES}


def with_rich_state(tensors: GraphTensors, ds: PilotDataset, schema: NetworkSchema) -> GraphTensors:
    """Graph tensors with the RICH_COLUMNS appended to the item, line and supplier nodes."""
    weeks = np.asarray(tensors.weeks)
    keys = {t: [n[len(schema.node_types[t].id_prefix):] for n in tensors.node_ids[t]] for t in (NS, RES, SUP)}
    extra = {NS: _items(ds, weeks, keys[NS]), RES: _lines(ds, weeks, keys[RES]),
             SUP: _suppliers(ds, weeks, keys[SUP])}
    x, names = dict(tensors.x), dict(tensors.feature_names)
    for t, arr in extra.items():
        if any(c in names[t] for c in RICH_COLUMNS[t]):
            raise ValueError(f"{t} already has rich-state columns")
        base = np.asarray(x[t])
        x[t] = np.concatenate([base.astype(np.float64), arr], axis=-1).astype(base.dtype)
        names[t] = tuple(names[t]) + RICH_COLUMNS[t]
    return replace(tensors, x=MappingProxyType(x), feature_names=MappingProxyType(names))


# --------------------------------------------------------------------------- helpers

def _grid(df: pd.DataFrame, week: str, key: str, value: str, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    """[T, n] values per (week, key); missing = 0."""
    if df.empty:
        return np.zeros((len(weeks), len(keys)))
    wide = df.pivot_table(index=week, columns=key, values=value, aggfunc="sum")
    return wide.reindex(index=weeks, columns=keys).fillna(0.0).to_numpy(np.float64)


def _lags(grid: np.ndarray, n: int) -> np.ndarray:
    """[T, k] -> [T, k, n]: lag j = the value j-1 weeks before (0 before the first week)."""
    out = np.zeros(grid.shape + (n,))
    for j in range(n):
        out[j:, :, j] = grid[: len(grid) - j]
    return out


def _por(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    sp = ds.table("tx_supply_plan") if ds.has("tx_supply_plan") else pd.DataFrame()
    blocks = []
    for col in ("planned_start", "firm_receipts", "requirement"):
        lag = np.zeros((len(weeks), len(keys), POR_LAGS))
        for j in range(1, POR_LAGS + 1):
            part = sp[sp["lag"] == j] if not sp.empty else sp
            lag[:, :, j - 1] = _grid(part, "week_made", "sku", col, weeks, keys)
        blocks.append(lag)
    return np.concatenate(blocks, axis=-1)


def _open_orders(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Overdue open quantity and weeks to the next promise, at the close of each week."""
    po = ds.table("tx_purchase_orders")
    received = ds.table("tx_goods_receipts").set_index("po_id")["week_received"] if "po_id" in po else None
    got = po["po_id"].map(received).fillna(np.inf).to_numpy() if received is not None else np.full(len(po), np.inf)
    placed, promised = po["week_placed"].to_numpy(), po["promised_week"].to_numpy()
    qty, sku = po["qty_ordered"].to_numpy(float), po["sku"].to_numpy()
    pos = {k: i for i, k in enumerate(keys)}
    overdue = np.zeros((len(weeks), len(keys)))
    nxt = np.full((len(weeks), len(keys)), float(NO_PROMISE))
    for t_i, w in enumerate(weeks):
        open_ = (placed <= w) & (got > w)
        for i in np.flatnonzero(open_):
            k = pos.get(sku[i])
            if k is None:
                continue
            if promised[i] <= w:
                overdue[t_i, k] += qty[i]
            else:
                nxt[t_i, k] = min(nxt[t_i, k], float(min(promised[i] - w, NO_PROMISE)))
    return overdue, nxt


def _priority_boost(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    out = np.zeros((len(weeks), len(keys)))
    if not ds.has("tx_sop_decisions"):
        return out
    pos = {k: i for i, k in enumerate(keys)}
    dec = ds.table("tx_sop_decisions")
    for r in dec[dec["lever"] == "reallocate"].itertuples(index=False):
        k = pos.get(r.target)
        if k is not None:                       # decided at the cycle week, in force first..last
            on = (weeks >= r.cycle_week) & (weeks + 1 >= r.first_week) & (weeks + 1 <= r.last_week)
            out[on, k] = 1.0
    return out


def _items(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    skus = ds.table("mdm_skus").set_index("sku")
    finished = np.array([skus.at[k, "type"] == "finished" for k in keys])
    bought = np.array([skus.at[k, "make_or_buy"] == "buy" for k in keys])
    bl = ds.table("tx_backlog")
    due = _grid(bl, "week", "sku", "open_due", weeks, keys)
    deferred = _grid(bl, "week", "sku", "open_deferred", weeks, keys)
    overdue, nxt = _open_orders(ds, weeks, keys)
    now = np.stack([due, deferred, overdue, nxt, _priority_boost(ds, weeks, keys)], axis=-1)

    led = ds.table("tx_ledger")
    demand = _grid(ds.table("tx_demand"), "week", "sku", "actual", weeks, keys)
    use = np.where(finished, demand, _grid(led, "week", "sku", "consumed", weeks, keys))
    supply = _grid(led, "week", "sku", "receipts", weeks, keys) + _grid(led, "week", "sku", "produced", weeks, keys)
    new_bl = _grid(bl, "week", "sku", "new_backlog", weeks, keys)
    alloc = ds.table("tx_allocation")
    cut = _grid(alloc.assign(cut=alloc["requested"] - alloc["allocated"]), "week", "sku", "cut", weeks, keys)
    gr = ds.table("tx_goods_receipts")
    late = _grid(gr[gr["week_received"] > gr["promised_week"]], "week_received", "sku", "qty_received", weeks, keys)
    short = np.where(finished, new_bl, np.where(bought, late, cut))
    hist = np.concatenate([_lags(use, HISTORY), _lags(supply, HISTORY), _lags(short, HISTORY)], axis=-1)
    return np.concatenate([_por(ds, weeks, keys), now, hist], axis=-1)


def _lines(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    lp = ds.table("tx_supply_plan_lines") if ds.has("tx_supply_plan_lines") else pd.DataFrame()
    plan = np.zeros((len(weeks), len(keys), 2 * POR_LAGS))
    for j in range(1, POR_LAGS + 1):
        part = lp[lp["lag"] == j] if not lp.empty else lp
        plan[:, :, j - 1] = _grid(part, "week_made", "line", "planned_capacity", weeks, keys)
        plan[:, :, POR_LAGS + j - 1] = _grid(part, "week_made", "line", "planned_load", weeks, keys)
    cap = ds.table("tx_capacity")
    avail = cap["available_capacity"] if "available_capacity" in cap else cap["nominal_capacity"]
    ot = cap["overtime_capacity"] if "overtime_capacity" in cap else 0.0
    cap = cap.assign(util=(cap["used"] / avail.where(avail > 0)).fillna(1.0),
                     outage=(1 - (avail - ot) / cap["nominal_capacity"]).clip(lower=0))
    hist = np.concatenate([_lags(_grid(cap, "week", "line", "util", weeks, keys), HISTORY),
                           _lags(_grid(cap, "week", "line", "outage", weeks, keys), HISTORY)], axis=-1)
    return np.concatenate([plan, hist], axis=-1)


def _suppliers(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    gr = ds.table("tx_goods_receipts")
    gr = gr.assign(n=1.0, late=(gr["week_received"] > gr["promised_week"]).astype(float),
                   short=(gr["qty_received"] < gr["qty_ordered"]).astype(float))
    hist = np.concatenate([_lags(_grid(gr, "week_received", "supplier", c, weeks, keys), HISTORY)
                           for c in ("n", "late", "short")], axis=-1)
    rec = KnownTables.from_dataset(ds).record.set_index(["week", "supplier"])[list(RECORD_FEATURES)]
    record = np.stack([rec.loc[[(int(w), k) for k in keys]].to_numpy(float) for w in weeks])
    return np.concatenate([hist, record], axis=-1)
