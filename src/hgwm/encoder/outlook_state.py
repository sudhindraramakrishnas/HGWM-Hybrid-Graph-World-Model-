"""Phase 6G.2: history inputs the outlook operators need that the 6F rich state does not hold.

Every column describes the CLOSE of state week w (appended after hgwm.encoder.rich_state):

  items (ns)
    hist_attain_l{1..8}    log((receipts + output + 1) / (lag-1 planned receipts + 1)) in weeks w, w-1, ...
    hist_fbias_l{1..8}     log((demand + 1) / (lag-1 DP forecast + 1)) in weeks w, w-1, ... (pumps; 0 others)
    hist_latelot_l{1..4}   lots due that week that had not completed (made parts)
    hist_cancel_l{1..4}    that week's new backlog was cancelled (pumps)
    hist_lump_l{1..4}      that week's new backlog joined the quarter-end lump (pumps)
    weeks_to_qend          weeks left in the fiscal quarter after w
    ss_boost_left          weeks a safety-stock boost still runs after w (0 = none)
  suppliers (sup)
    hist_delay_l{1..8}     mean weeks late (actual - promised) of the orders received that week

Weeks before the first week count as 0. Nothing here uses a value from after the close of w.
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.encoder.rich_state import HISTORY, _grid, _lags
from hgwm.graph.schema import NS, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors

SHORT_HISTORY = 4

NS_OUTLOOK = (tuple(f"hist_attain_l{j}" for j in range(1, HISTORY + 1))
              + tuple(f"hist_fbias_l{j}" for j in range(1, HISTORY + 1))
              + tuple(f"hist_{k}_l{j}" for k in ("latelot", "cancel", "lump") for j in range(1, SHORT_HISTORY + 1))
              + ("weeks_to_qend", "ss_boost_left"))
SUP_OUTLOOK = tuple(f"hist_delay_l{j}" for j in range(1, HISTORY + 1))
OUTLOOK_COLUMNS = {NS: NS_OUTLOOK, SUP: SUP_OUTLOOK}
HISTORY_PREFIX = ("hist_", "sum_")       # raw lags (6F / 6G.2) and compact summaries (6G.6)


def with_outlook_state(tensors: GraphTensors, ds: PilotDataset, schema: NetworkSchema) -> GraphTensors:
    """Graph tensors with OUTLOOK_COLUMNS appended to the item and supplier nodes."""
    weeks = np.asarray(tensors.weeks)
    keys = {t: [n[len(schema.node_types[t].id_prefix):] for n in tensors.node_ids[t]] for t in (NS, SUP)}
    extra = {NS: _items(ds, weeks, keys[NS]), SUP: _suppliers(ds, weeks, keys[SUP])}
    x, names = dict(tensors.x), dict(tensors.feature_names)
    for t, arr in extra.items():
        if any(c in names[t] for c in OUTLOOK_COLUMNS[t]):
            raise ValueError(f"{t} already has outlook columns")
        base = np.asarray(x[t])
        x[t] = np.concatenate([base.astype(np.float64), arr], axis=-1).astype(base.dtype)
        names[t] = tuple(names[t]) + OUTLOOK_COLUMNS[t]
    return replace(tensors, x=MappingProxyType(x), feature_names=MappingProxyType(names))


def history_columns(feature_names: dict[str, tuple[str, ...]], extra: dict[str, tuple[str, ...]] | None = None
                    ) -> dict[str, list[int]]:
    """Positions of the history inputs per node type (hist_* / sum_* + `extra`), for the snapshot-only variant."""
    extra = extra or {}
    return {t: [i for i, c in enumerate(cols) if c.startswith(HISTORY_PREFIX) or c in extra.get(t, ())]
            for t, cols in feature_names.items()}


def _items(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    led = ds.table("tx_ledger")
    supply = _grid(led, "week", "sku", "receipts", weeks, keys) + _grid(led, "week", "sku", "produced", weeks, keys)
    sp = ds.table("tx_supply_plan")
    lag1 = sp[sp["lag"] == 1]
    plan = _grid(lag1, "target_week", "sku", "planned_receipts", weeks, keys)
    attain = np.where((plan > 0) | (supply > 0), np.log((supply + 1.0) / (plan + 1.0)), 0.0)

    dem = ds.table("tx_demand")
    actual, fcst = _grid(dem, "week", "sku", "actual", weeks, keys), _grid(dem, "week", "sku", "forecast", weeks, keys)
    pumps = np.isin(keys, dem["sku"].unique())[None, :]
    fbias = np.where(pumps & ((actual > 0) | (fcst > 0)), np.log((actual + 1.0) / (fcst + 1.0)), 0.0)

    po = ds.table("tx_production_orders")
    late_lot = _grid(po[po["actual_completion_week"] > po["planned_completion_week"]].assign(one=1.0),
                     "planned_completion_week", "sku", "one", weeks, keys)
    bl = ds.table("tx_backlog")
    disp = bl["new_disposition"].fillna("")
    cancel = _grid(bl.assign(v=((bl["new_backlog"] > 0) & (disp == "cancel")).astype(float)), "week", "sku", "v", weeks, keys)
    lump = _grid(bl.assign(v=((bl["new_backlog"] > 0) & (disp == "lump")).astype(float)), "week", "sku", "v", weeks, keys)
    now = np.stack([np.repeat(_weeks_to_quarter_end(ds, weeks)[:, None], len(keys), axis=1),
                    _boost_left(ds, weeks, keys)], axis=-1)
    return np.concatenate([_lags(attain, HISTORY), _lags(fbias, HISTORY), _lags(late_lot, SHORT_HISTORY), _lags(cancel, SHORT_HISTORY),
                           _lags(lump, SHORT_HISTORY), now], axis=-1)


def _weeks_to_quarter_end(ds: PilotDataset, weeks: np.ndarray) -> np.ndarray:
    cal = ds.table("calendar")
    q = cal["fiscal_year"].astype(str) + cal["fiscal_quarter"].astype(str)
    end = cal.assign(q=q).groupby("q")["week"].transform("max")
    left = pd.Series((end - cal["week"]).to_numpy(float), index=cal["week"])
    return left.reindex(weeks).fillna(0.0).to_numpy(np.float64)


def _boost_left(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    if not ds.has("tx_safety_stock"):
        return np.zeros((len(weeks), len(keys)))
    ss = ds.table("tx_safety_stock")
    on = ss[(ss["boost"] > 0) & ss["boost_until"].notna()]
    left = on.assign(left=(on["boost_until"] - on["week"]).clip(lower=0).astype(float))
    return _grid(left, "week", "sku", "left", weeks, keys)


def _suppliers(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    gr = ds.table("tx_goods_receipts")
    gr = gr.assign(n=1.0, delay=(gr["actual_week"] - gr["promised_week"]).astype(float))
    n = _grid(gr, "week_received", "supplier", "n", weeks, keys)
    total = _grid(gr, "week_received", "supplier", "delay", weeks, keys)
    mean = np.where(n > 0, total / np.maximum(n, 1.0), 0.0)
    return _lags(mean, HISTORY)
