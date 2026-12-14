"""Phase 6G.6: compact history inputs - a few computed summaries instead of 8 raw weekly lags.

With ~540 training weeks the world encoder used the raw lags (hist_*, ~70 columns per item) to
memorise training weeks instead of learning from them, while gradient boosting found +3-9% of
history signal in the same data. As with the rationing arithmetic, the arithmetic is done for the
model: `compact_history` drops every hist_* column and appends these sum_* columns, all known at
the close of state week w (weeks before week 1 count as empty):

  items (ns)      sum_fbias_{4,13}w      log((demand + 1) / (lag-1 DP forecast + 1)) over the window (pumps)
                  sum_attain_{4,13}w     log((receipts + output + 1) / (lag-1 planned receipts + 1))
                  sum_use_{4,13}w        mean weekly demand (pumps) / consumption (parts)
                  sum_supply_4w          mean weekly receipts + good output
                  sum_short_{4,13}w      share of weeks short (pumps: backlog added; made: plan cut;
                                         bought: a late arrival)
                  sum_since_short        weeks since the last short week (cap 26)
                  sum_latelot_{4,13}w    late share of the lots due in the window (made parts)
                  sum_cancel_13w, sum_lump_13w   share of short weeks whose backlog was cancelled / lumped
  lines (res)     sum_util_{2,4,13}w, sum_outage_13w, sum_overload_{4,8}w (share of weeks at >= 90% use)
  suppliers (sup) sum_late_{2,4}w        late share of the orders received (0 = none received)
                  sum_delay_{2,4,13}w    mean weeks late vs promise of the orders received (0 = none)
                  sum_since_late         weeks since the last late delivery (cap 26)
                  (+ the 4 / 13-week delivery record, hgwm.operators.known.RECORD_FEATURES)
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np

from hgwm.data.loader import PilotDataset
from hgwm.encoder.outlook_state import with_outlook_state
from hgwm.encoder.rich_state import _grid, with_rich_state
from hgwm.graph.schema import NS, RES, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors

SUMMARY_PREFIX = "sum_"
RAW_PREFIX = "hist_"
SINCE_CAP = 26
OVERLOAD = 0.9

NS_SUMMARY = ("sum_fbias_4w", "sum_fbias_13w", "sum_attain_4w", "sum_attain_13w", "sum_use_4w", "sum_use_13w",
              "sum_supply_4w", "sum_short_4w", "sum_short_13w", "sum_since_short", "sum_latelot_4w", "sum_latelot_13w",
              "sum_cancel_13w", "sum_lump_13w")
RES_SUMMARY = ("sum_util_2w", "sum_util_4w", "sum_util_13w", "sum_outage_13w", "sum_overload_4w", "sum_overload_8w")
SUP_SUMMARY = ("sum_late_2w", "sum_late_4w", "sum_delay_2w", "sum_delay_4w", "sum_delay_13w", "sum_since_late")
SUMMARY_COLUMNS = {NS: NS_SUMMARY, RES: RES_SUMMARY, SUP: SUP_SUMMARY}


KEEP_RAW = (SUP,)     # suppliers keep their weekly lags too: the summaries lost most of their signal
                     # (boosting: late share +5.6% -> +1.7%), and 12 supplier nodes add few inputs


def compact_history(tensors: GraphTensors, ds: PilotDataset, schema: NetworkSchema,
                    keep_raw: tuple[str, ...] = KEEP_RAW) -> GraphTensors:
    """The 6F + 6G state with the raw hist_* lags replaced by SUMMARY_COLUMNS (node types in
    `keep_raw` keep their lags and get the summaries as well)."""
    full = with_outlook_state(with_rich_state(tensors, ds, schema), ds, schema)
    weeks = np.asarray(full.weeks)
    keys = {t: [n[len(schema.node_types[t].id_prefix):] for n in full.node_ids[t]] for t in (NS, RES, SUP)}
    extra = {NS: _items(ds, weeks, keys[NS]), RES: _lines(ds, weeks, keys[RES]), SUP: _suppliers(ds, weeks, keys[SUP])}
    x, names = dict(full.x), dict(full.feature_names)
    for t in names:
        keep = [i for i, c in enumerate(names[t]) if t in keep_raw or not c.startswith(RAW_PREFIX)]
        base = np.asarray(x[t])
        arr = base[..., keep].astype(np.float64)
        cols = tuple(names[t][i] for i in keep)
        if t in extra:
            arr = np.concatenate([arr, extra[t]], axis=-1)
            cols = cols + SUMMARY_COLUMNS[t]
        x[t], names[t] = arr.astype(base.dtype), cols
    return replace(full, x=MappingProxyType(x), feature_names=MappingProxyType(names))


# --------------------------------------------------------------------------- window helpers

def _window(g: np.ndarray, n: int) -> np.ndarray:
    """[T, k] row t = sum of rows t-n+1..t (rows before the first count as 0)."""
    c = np.vstack([np.zeros((1, g.shape[1])), np.cumsum(g, axis=0)])
    idx = np.arange(1, len(g) + 1)
    return c[idx] - c[np.maximum(idx - n, 0)]


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def _since(flag: np.ndarray) -> np.ndarray:
    """[T, k] weeks since the flag was last on (0 = this week), capped."""
    out = np.full(flag.shape, float(SINCE_CAP))
    last = np.full(flag.shape[1], -np.inf)
    for t in range(len(flag)):
        last = np.where(flag[t] > 0, t, last)
        out[t] = np.minimum(t - last, SINCE_CAP)
    return out


# --------------------------------------------------------------------------- per node type

def _items(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    skus = ds.table("mdm_skus").set_index("sku")
    finished = np.array([skus.at[k, "type"] == "finished" for k in keys])
    bought = np.array([skus.at[k, "make_or_buy"] == "buy" for k in keys])
    dem, led = ds.table("tx_demand"), ds.table("tx_ledger")
    actual, fcst = _grid(dem, "week", "sku", "actual", weeks, keys), _grid(dem, "week", "sku", "forecast", weeks, keys)
    supply = _grid(led, "week", "sku", "receipts", weeks, keys) + _grid(led, "week", "sku", "produced", weeks, keys)
    use = np.where(finished, actual, _grid(led, "week", "sku", "consumed", weeks, keys))
    sp = ds.table("tx_supply_plan")
    plan = _grid(sp[sp["lag"] == 1], "target_week", "sku", "planned_receipts", weeks, keys)

    bl = ds.table("tx_backlog")
    disp = bl["new_disposition"].fillna("")
    new_bl = _grid(bl, "week", "sku", "new_backlog", weeks, keys)
    cancel = _grid(bl.assign(v=((bl["new_backlog"] > 0) & (disp == "cancel")).astype(float)), "week", "sku", "v", weeks, keys)
    lump = _grid(bl.assign(v=((bl["new_backlog"] > 0) & (disp == "lump")).astype(float)), "week", "sku", "v", weeks, keys)
    alloc = ds.table("tx_allocation")
    cut = _grid(alloc.assign(cut=alloc["requested"] - alloc["allocated"]), "week", "sku", "cut", weeks, keys)
    gr = ds.table("tx_goods_receipts")
    late_in = _grid(gr[gr["week_received"] > gr["promised_week"]], "week_received", "sku", "qty_received", weeks, keys)
    short = (np.where(finished, new_bl, np.where(bought, late_in, cut)) > 0).astype(float)
    po = ds.table("tx_production_orders")
    lots = _grid(po.assign(n=1.0), "planned_completion_week", "sku", "n", weeks, keys)
    late_lots = _grid(po[po["actual_completion_week"] > po["planned_completion_week"]].assign(n=1.0),
                      "planned_completion_week", "sku", "n", weeks, keys)

    def logratio(a, b, n):
        sa, sb = _window(a, n), _window(b, n)
        return np.where((sa > 0) | (sb > 0), np.log((sa + 1.0) / (sb + 1.0)), 0.0)

    fbias = {n: np.where(finished[None, :], logratio(actual, fcst, n), 0.0) for n in (4, 13)}
    cols = [fbias[4], fbias[13], logratio(supply, plan, 4), logratio(supply, plan, 13),
            _window(use, 4) / 4, _window(use, 13) / 13, _window(supply, 4) / 4,
            _window(short, 4) / 4, _window(short, 13) / 13, _since(short),
            _ratio(_window(late_lots, 4), _window(lots, 4)), _ratio(_window(late_lots, 13), _window(lots, 13)),
            _ratio(_window(cancel, 13), _window(short * finished, 13)),
            _ratio(_window(lump, 13), _window(short * finished, 13))]
    return np.stack(cols, axis=-1)


def _lines(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    cap = ds.table("tx_capacity")
    avail = cap["available_capacity"] if "available_capacity" in cap else cap["nominal_capacity"]
    ot = cap["overtime_capacity"] if "overtime_capacity" in cap else 0.0
    cap = cap.assign(util=(cap["used"] / avail.where(avail > 0)).fillna(1.0),
                     outage=(1 - (avail - ot) / cap["nominal_capacity"]).clip(lower=0))
    util = _grid(cap, "week", "line", "util", weeks, keys)
    outage = _grid(cap, "week", "line", "outage", weeks, keys)
    over = (util >= OVERLOAD).astype(float)
    return np.stack([_window(util, 2) / 2, _window(util, 4) / 4, _window(util, 13) / 13, _window(outage, 13) / 13,
                     _window(over, 4) / 4, _window(over, 8) / 8], axis=-1)


def _suppliers(ds: PilotDataset, weeks: np.ndarray, keys: list[str]) -> np.ndarray:
    gr = ds.table("tx_goods_receipts")
    gr = gr.assign(n=1.0, delay=(gr["actual_week"] - gr["promised_week"]).astype(float),
                   late=(gr["actual_week"] > gr["promised_week"]).astype(float))
    n = _grid(gr, "week_received", "supplier", "n", weeks, keys)
    delay = _grid(gr, "week_received", "supplier", "delay", weeks, keys)
    late = _grid(gr, "week_received", "supplier", "late", weeks, keys)
    return np.stack([_ratio(_window(late, 2), _window(n, 2)), _ratio(_window(late, 4), _window(n, 4)),
                     _ratio(_window(delay, 2), _window(n, 2)), _ratio(_window(delay, 4), _window(n, 4)),
                     _ratio(_window(delay, 13), _window(n, 13)), _since(late)], axis=-1)
