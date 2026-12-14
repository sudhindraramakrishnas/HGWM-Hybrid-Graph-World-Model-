"""Phase 6G.1: history-driven outlook targets (G1-G7) and the simple history rules they must beat.

For the graph row of state week w (the close of w) every outlook looks at weeks k..k+3, k = w+1:

  G1 suppliers  late_share   share of the orders promised in k..k+3 that arrive after the promise
                delay        mean weeks late (actual - promised) of those orders
                short_share  share of those orders received short
                rule: the supplier's own trailing 13-week rates (receipts up to w)
  G2            = G1, scored on sub-supplier episode weeks (scripts/outlook_6g.py; no own target)
  G3 pumps      dem_l1, dem_4w   log((actual + 1) / (DP forecast + 1)) for week k and for k..k+3,
                                 the forecast published at the close of w; three quantiles
                rule: the trailing 13-week bias of the lag-1 forecast (alternative: the forecast, 0)
  G4 pumps      disp_cancel, disp_lump   week k's new backlog cancels / joins the quarter-end lump
                                         (else it waits); only weeks with new backlog
                bl_cleared   backlog shipped in k..k+3 / backlog open at the close of w (cap 1)
                rule: the trailing 13-week mix; the trailing weekly clear rate over 4 weeks
  G5 made parts lot_late     share of the lots started in k..k+3 that complete after plan
     lines      line_attain  good output / planned starts of lots started in k..k+3
                rule: trailing 13-week late share (lots due by w); trailing attainment of the
                lots started 4-16 weeks before (all complete by w)
  G6 items      ss_boost     a safety-stock boost is in force in week k            rule: same as w
     pumps      sop_raise, sop_trim, sop_realloc   the next S&OP cycle (in k..k+3) takes this lever
     bought     sop_expedite                       on the item; NaN when no cycle falls in k..k+3
     lines      sop_overtime                       rule: what the previous cycle decided
  G7 items      attain       log((receipts + output in k..k+3 + 1) / (planned receipts + 1)), the
                             plan of record published at the close of w; only items with a plan
                rule: trailing 13-week attainment against the lag-1 plan

Targets are NaN where they do not apply. Rules use only values known at the close of w.
Rows whose 4 weeks run past the end of their split (or past week 221) get no target, so a
training label never reads a validation week (`horizon_mask`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.graph.schema import NS, RES, SUP

HORIZON = 4
TRAIL = 13
QUANTILES = (0.1, 0.5, 0.9)
SPLIT_ENDS = (182, 221)          # train, validation ends (config/splits.yaml); test weeks never used
ATTAIN_CAP = 3.0


@dataclass(frozen=True)
class OutlookColumn:
    name: str
    group: str          # G1..G7
    node_type: str
    kind: str           # share (0..1) | flag (0/1) | level (real) | quantile (real, 3 quantiles)


OUTLOOK = (
    OutlookColumn("late_share", "G1", SUP, "share"),
    OutlookColumn("delay", "G1", SUP, "level"),
    OutlookColumn("short_share", "G1", SUP, "share"),
    OutlookColumn("dem_l1", "G3", NS, "quantile"),
    OutlookColumn("dem_4w", "G3", NS, "quantile"),
    OutlookColumn("disp_cancel", "G4", NS, "flag"),
    OutlookColumn("disp_lump", "G4", NS, "flag"),
    OutlookColumn("bl_cleared", "G4", NS, "share"),
    OutlookColumn("lot_late", "G5", NS, "share"),
    OutlookColumn("line_attain", "G5", RES, "level"),
    OutlookColumn("ss_boost", "G6", NS, "flag"),
    OutlookColumn("sop_raise", "G6", NS, "flag"),
    OutlookColumn("sop_trim", "G6", NS, "flag"),
    OutlookColumn("sop_realloc", "G6", NS, "flag"),
    OutlookColumn("sop_expedite", "G6", NS, "flag"),
    OutlookColumn("sop_overtime", "G6", RES, "flag"),
    OutlookColumn("attain", "G7", NS, "level"),
)
OUTLOOK_TYPES = (NS, RES, SUP)


def columns(node_type: str) -> tuple[OutlookColumn, ...]:
    return tuple(c for c in OUTLOOK if c.node_type == node_type)


def width(col: OutlookColumn) -> int:
    return len(QUANTILES) if col.kind == "quantile" else 1


@dataclass(frozen=True)
class OutlookArrays:
    target: dict[str, np.ndarray]   # node type -> [T, n, C] (C = columns(t)), NaN = no target
    base: dict[str, np.ndarray]     # node type -> [T, n, C] the history rule (point), NaN = no history


# --------------------------------------------------------------------------- week grids

def _grid(df: pd.DataFrame, week: str, key: str, value: str, keys: list[str], last: int) -> np.ndarray:
    """[last, n]: row i = week i+1 (weeks 1..last), summed; missing = 0."""
    out = np.zeros((last, len(keys)))
    if df.empty:
        return out
    d = df[(df[week] >= 1) & (df[week] <= last)]
    if d.empty:
        return out
    wide = d.pivot_table(index=week, columns=key, values=value, aggfunc="sum")
    return wide.reindex(index=range(1, last + 1), columns=keys).fillna(0.0).to_numpy(np.float64)


def _cum(g: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, g.shape[1])), np.cumsum(g, axis=0)])     # c[i] = weeks 1..i


def _fwd(g: np.ndarray, weeks: np.ndarray, h: int = HORIZON) -> np.ndarray:
    """[T, n]: sum over weeks w+1..w+h; NaN where w+h runs past the last week."""
    c, last, w = _cum(g), len(g), np.asarray(weeks)
    out = c[np.clip(w + h, 0, last)] - c[np.clip(w, 0, last)]
    out[(w + h > last) | (w < 0)] = np.nan
    return out


def _back(g: np.ndarray, weeks: np.ndarray, n: int = TRAIL, lag: int = 0) -> np.ndarray:
    """[T, n]: sum over weeks w-lag-n+1..w-lag (weeks before week 1 count as 0)."""
    c, last, w = _cum(g), len(g), np.asarray(weeks)
    return c[np.clip(w - lag, 0, last)] - c[np.clip(w - lag - n, 0, last)]


def _at(g: np.ndarray, weeks: np.ndarray, offset: int) -> np.ndarray:
    """[T, n]: the value of week w+offset (NaN outside 1..last)."""
    idx = np.asarray(weeks) + offset - 1
    ok = (idx >= 0) & (idx < len(g))
    out = np.full((len(idx), g.shape[1]), np.nan)
    out[ok] = g[idx[ok]]
    return out


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def _logratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.log((a + 1.0) / (b + 1.0))


def _only(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask[None, :], arr, np.nan)


# --------------------------------------------------------------------------- per node type

def _suppliers(ds: PilotDataset, weeks: np.ndarray, keys: list[str], last: int):
    po, gr = ds.table("tx_purchase_orders"), ds.table("tx_goods_receipts")
    got = gr.drop_duplicates("po_id").set_index("po_id")
    o = po.assign(actual=po["po_id"].map(got["actual_week"]), recv=po["po_id"].map(got["qty_received"]))
    received = o["actual"].notna()
    o = o.assign(n=1.0, n_recv=received.astype(float),
                 late=(~received | (o["actual"] > o["promised_week"])).astype(float),
                 delay=(o["actual"] - o["promised_week"]).fillna(0.0),
                 short=(received & (o["recv"] < o["qty_ordered"])).astype(float))
    f = {c: _fwd(_grid(o, "promised_week", "supplier", c, keys, last), weeks) for c in ("n", "n_recv", "late", "delay", "short")}
    target = np.stack([_div(f["late"], f["n"]), _div(f["delay"], f["n_recv"]), _div(f["short"], f["n_recv"])], -1)
    r = gr.assign(n=1.0, late=(gr["actual_week"] > gr["promised_week"]).astype(float),
                  delay=(gr["actual_week"] - gr["promised_week"]).astype(float),
                  short=(gr["qty_received"] < gr["qty_ordered"]).astype(float))
    b = {c: _back(_grid(r, "actual_week", "supplier", c, keys, last), weeks) for c in ("n", "late", "delay", "short")}
    base = np.stack([_div(b["late"], b["n"]), _div(b["delay"], b["n"]), _div(b["short"], b["n"])], -1)
    return target, base


def _sop_flags(ds: PilotDataset, weeks: np.ndarray, keys: list[str], last: int, lever: str):
    """(next cycle in k..k+3 takes `lever` on the node, previous cycle did) - NaN without a cycle."""
    n = (len(weeks), len(keys))
    if not ds.has("tx_sop_decisions") or not ds.has("tx_sop_cycles"):
        return np.full(n, np.nan), np.full(n, np.nan)
    cycles = np.sort(ds.table("tx_sop_cycles")["cycle_week"].unique())
    dec = ds.table("tx_sop_decisions")
    d = _grid(dec[dec["lever"] == lever].assign(one=1.0), "cycle_week", "target", "one", keys, last) > 0
    nxt_i = np.searchsorted(cycles, weeks + 1)                       # first cycle >= k
    prv_i = np.searchsorted(cycles, weeks, side="right") - 1         # last cycle <= w
    target, base = np.full(n, np.nan), np.full(n, np.nan)
    for i, w in enumerate(weeks):
        if nxt_i[i] < len(cycles) and cycles[nxt_i[i]] <= w + HORIZON and cycles[nxt_i[i]] <= last:
            target[i] = d[cycles[nxt_i[i]] - 1]
        if prv_i[i] >= 0:
            base[i] = d[cycles[prv_i[i]] - 1]
    return target, base


def _demand(ds, weeks, keys, last, pumps):
    actual = _grid(ds.table("tx_demand"), "week", "sku", "actual", keys, last)
    fs = ds.table("tx_forecast_snapshots")
    by_lag = {j: _grid(fs[fs["lag"] == j], "week_made", "sku", "forecast",
                       keys, last) for j in range(1, HORIZON + 1)}
    f = {j: _at(by_lag[j], weeks, 0) for j in by_lag}                 # made at the close of w
    a = {j: _at(actual, weeks, j) for j in by_lag}                    # week w+j
    dem_l1 = _logratio(a[1], f[1])
    dem_4w = _logratio(sum(a.values()), sum(f.values()))
    lag1_for_target = np.vstack([np.zeros((1, len(keys))), by_lag[1][:-1]])   # row of week t = made at t-1
    bias = _logratio(_back(actual, weeks), _back(lag1_for_target, weeks))
    return [_only(dem_l1, pumps), _only(dem_4w, pumps)], [_only(bias, pumps), _only(bias, pumps)]


def _backlog(ds, weeks, keys, last, pumps):
    bl = ds.table("tx_backlog")
    disp = bl["new_disposition"].fillna("")
    bl = bl.assign(any=(bl["new_backlog"] > 0).astype(float),
                   cancel=((bl["new_backlog"] > 0) & (disp == "cancel")).astype(float),
                   lump=((bl["new_backlog"] > 0) & (disp == "lump")).astype(float))
    g = {c: _grid(bl, "week", "sku", c, keys, last) for c in ("any", "cancel", "lump", "shipped_from_backlog", "open_total")}
    has = _at(g["any"], weeks, 1) > 0
    targets = [np.where(has, _at(g[c], weeks, 1), np.nan) for c in ("cancel", "lump")]
    trail_any = _back(g["any"], weeks)
    bases = [_div(_back(g[c], weeks), trail_any) for c in ("cancel", "lump")]
    open_w = _at(g["open_total"], weeks, 0)
    cleared = np.clip(_div(_fwd(g["shipped_from_backlog"], weeks), open_w), 0.0, 1.0)
    open_prev = np.vstack([np.zeros((1, len(keys))), g["open_total"][:-1]])
    rate = np.clip(_div(_back(g["shipped_from_backlog"], weeks), _back(open_prev, weeks)), 0.0, 1.0)
    base_cleared = 1.0 - (1.0 - rate) ** HORIZON
    return ([_only(t, pumps) for t in (*targets, cleared)], [_only(b, pumps) for b in (*bases, base_cleared)])


def _lots(ds, weeks, keys, last):
    po = ds.table("tx_production_orders")
    po = po.assign(n=1.0, late=(po["actual_completion_week"] > po["planned_completion_week"]).astype(float))
    target = _div(_fwd(_grid(po, "start_week", "sku", "late", keys, last), weeks),
                  _fwd(_grid(po, "start_week", "sku", "n", keys, last), weeks))
    base = _div(_back(_grid(po, "planned_completion_week", "sku", "late", keys, last), weeks),
                _back(_grid(po, "planned_completion_week", "sku", "n", keys, last), weeks))
    return target, base


def _safety_boost(ds, weeks, keys, last):
    n = (len(weeks), len(keys))
    if not ds.has("tx_safety_stock"):
        return np.full(n, np.nan), np.full(n, np.nan)
    ss = ds.table("tx_safety_stock")
    on = _grid(ss.assign(on=(ss["boost"] > 0).astype(float)), "week", "sku", "on", keys, last) > 0
    present = np.isin(keys, ss["sku"].unique())
    return _only(_at(on.astype(float), weeks, 1), present), _only(_at(on.astype(float), weeks, 0), present)


def _attainment(ds, weeks, keys, last):
    led = ds.table("tx_ledger")
    supply = _grid(led, "week", "sku", "receipts", keys, last) + _grid(led, "week", "sku", "produced", keys, last)
    sp = ds.table("tx_supply_plan")
    by_lag = {j: _grid(sp[sp["lag"] == j], "week_made", "sku", "planned_receipts", keys, last)
              for j in range(1, HORIZON + 1)}
    plan = sum(_at(by_lag[j], weeks, 0) for j in by_lag)
    target = np.where(plan > 0, np.clip(_logratio(_fwd(supply, weeks), plan), -ATTAIN_CAP, ATTAIN_CAP), np.nan)
    lag1_for_target = np.vstack([np.zeros((1, len(keys))), by_lag[1][:-1]])
    tp = _back(lag1_for_target, weeks)
    base = np.where(tp > 0, np.clip(_logratio(_back(supply, weeks), tp), -ATTAIN_CAP, ATTAIN_CAP), np.nan)
    return target, base


def _items(ds: PilotDataset, weeks: np.ndarray, keys: list[str], last: int):
    skus = ds.table("mdm_skus").set_index("sku")
    pumps = np.array([skus.at[k, "type"] == "finished" for k in keys])
    bought = np.array([skus.at[k, "make_or_buy"] == "buy" for k in keys])
    t, b = {}, {}
    (t["dem_l1"], t["dem_4w"]), (b["dem_l1"], b["dem_4w"]) = _demand(ds, weeks, keys, last, pumps)
    (t["disp_cancel"], t["disp_lump"], t["bl_cleared"]), (b["disp_cancel"], b["disp_lump"], b["bl_cleared"]) = \
        _backlog(ds, weeks, keys, last, pumps)
    t["lot_late"], b["lot_late"] = _lots(ds, weeks, keys, last)
    t["ss_boost"], b["ss_boost"] = _safety_boost(ds, weeks, keys, last)
    for name, lever, mask in (("sop_raise", "raise", pumps), ("sop_trim", "trim", pumps),
                              ("sop_realloc", "reallocate", pumps), ("sop_expedite", "expedite", bought)):
        tt, bb = _sop_flags(ds, weeks, keys, last, lever)
        t[name], b[name] = _only(tt, mask), _only(bb, mask)
    t["attain"], b["attain"] = _attainment(ds, weeks, keys, last)
    cols = [c.name for c in columns(NS)]
    return np.stack([t[c] for c in cols], -1), np.stack([b[c] for c in cols], -1)


def _lines(ds: PilotDataset, weeks: np.ndarray, keys: list[str], last: int):
    pr = ds.table("tx_production")
    plan, good = _grid(pr, "week", "line", "plan", keys, last), _grid(pr, "week", "line", "actual", keys, last)
    attain_t = _div(_fwd(good, weeks), _fwd(plan, weeks))
    attain_b = _div(_back(good, weeks, lag=HORIZON), _back(plan, weeks, lag=HORIZON))   # lots complete by w
    ot_t, ot_b = _sop_flags(ds, weeks, keys, last, "overtime")
    return np.stack([attain_t, ot_t], -1), np.stack([attain_b, ot_b], -1)


def build_outlook(ds: PilotDataset, weeks, node_keys: dict[str, list[str]]) -> OutlookArrays:
    """Targets and history rules for every state week in `weeks` (rows) and node (columns).
    `node_keys` = node type -> the table keys of its nodes, in graph order (sku / line / supplier)."""
    weeks = np.asarray(weeks, dtype=int)
    last = int(max(ds.weeks))
    tn, bn = _items(ds, weeks, node_keys[NS], last)
    tr, br = _lines(ds, weeks, node_keys[RES], last)
    ts, bs = _suppliers(ds, weeks, node_keys[SUP], last)
    return OutlookArrays({NS: tn, RES: tr, SUP: ts}, {NS: bn, RES: br, SUP: bs})


def horizon_mask(weeks, ends=SPLIT_ENDS, h: int = HORIZON) -> np.ndarray:
    """[T] True where week k = w+1 is an example (k >= 2) and k..k+h-1 stay inside k's split."""
    k = np.asarray(weeks) + 1
    end = np.full(k.shape, -1)
    for e in sorted(ends, reverse=True):
        end = np.where(k <= e, e, end)
    return (k >= 2) & (end > 0) & (k + h - 1 <= end)
