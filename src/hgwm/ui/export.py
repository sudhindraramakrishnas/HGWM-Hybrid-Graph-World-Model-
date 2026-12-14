"""Export one dataset as compact JSON for the network viewer.

Every number is taken from the recorded tables or the Phase 2 KPI layer; the
viewer only lays them out. Weekly series are columnar lists aligned to `weeks`.
Scenario events come from the answer key and are shown in the viewer only.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hgwm.data.loader import DatasetError, PilotDataset, load_ground_truth
from hgwm.kpi.inventory import inventory_weekly
from hgwm.ui.narrative import week_summaries
from hgwm.ui.status import line_status, stock_status, supplier_status
from hgwm.ui.week_view import week_view

SCHEMA_VERSION = 1
REQUIRED = ("calendar", "tx_ledger", "tx_backlog", "tx_allocation", "tx_supplier_quotes")
EVENT_GROUPS = {
    "line_outage": "stoppage", "capacity_expansion": "capacity",
    "demand_spike": "demand", "demand_dip": "demand", "tender_pulse": "demand", "execution_pause": "demand",
    "supply_short": "supplier", "unreliable": "supplier", "lead_time_requote": "supplier",
    "lead_time_drift": "supplier",
    "commodity": "cost", "freight_surge": "cost", "fuel_spike": "cost",
}


def export_dataset(ds: PilotDataset, name: str) -> dict[str, Any]:
    missing = [t for t in REQUIRED if not ds.has(t)]
    if missing:
        raise DatasetError(f"the viewer needs {missing} (v2 synthetic data)")
    weeks = list(ds.weeks)
    cal = ds.table("calendar").set_index("week").loc[weeks]
    events = load_ground_truth(ds.root) if (ds.root / "events_ground_truth.csv").exists() else None
    out = {
        "schema": SCHEMA_VERSION, "name": name, "weeks": weeks,
        "dates": cal["week_start_date"].tolist(),
        "fy": cal["fiscal_year"].tolist(), "fq": cal["fiscal_quarter"].tolist(),
        "skus": _skus(ds, weeks),
        "bom": [[r.child_sku, r.parent_sku, float(r.qty_per)] for r in ds.table("mdm_bom").itertuples()],
        "lines": _lines(ds, weeks, events),
        "suppliers": _suppliers(ds, weeks),
        "orders": _orders(ds),
        "expedites": _expedites(ds),
        "events": _events(events),
    }
    out["kpi"] = _kpis(out, ds, weeks)
    out.update(_plans(ds, weeks))
    out["wk"] = week_view(ds, weeks, out.get("horizon") or 13)
    out["summary"] = week_summaries(out)
    return out


# --------------------------------------------------------------------------- helpers

def _by_week(df: pd.DataFrame, key: str, value: str, keys, weeks, fill=0.0) -> dict[str, list]:
    wide = df.pivot_table(index="week", columns=key, values=value, aggfunc="sum")
    wide = wide.reindex(index=weeks, columns=list(keys)).fillna(fill)
    return {k: _clean(wide[k]) for k in keys}


def _clean(s: pd.Series | np.ndarray, digits: int = 2) -> list:
    arr = np.round(np.asarray(s, dtype=float), digits)
    return [int(v) if float(v).is_integer() else float(v) for v in arr]


def _skus(ds: PilotDataset, weeks: list[int]) -> dict[str, Any]:
    master = ds.table("mdm_skus").set_index("sku")
    skus = list(master.index)
    led = ds.table("tx_ledger")
    inv = inventory_weekly(ds)
    demand = ds.table("tx_demand")
    bl = ds.table("tx_backlog")
    alloc = ds.table("tx_allocation")
    prod = ds.table("tx_production")
    series: dict[str, dict[str, list]] = {s: {} for s in skus}
    fields = {
        "on_hand": (led, "closing"), "receipts": (led, "receipts"), "produced": (led, "produced"),
        "consumed": (led, "consumed"), "shipped": (led, "shipped"),
        "safety_stock": (inv, "safety_stock"), "cover": (inv, "cover_weeks"), "excess": (inv, "excess_qty"),
        "pipeline": (ds.table("tx_pipeline"), "in_transit_qty"),
        "forecast": (demand, "forecast"), "demand": (demand, "actual"),
        "plan": (alloc, "requested"), "allocated": (alloc, "allocated"), "started": (alloc, "started"),
        "good": (prod[prod["week"] >= 1], "actual"),
        "new_backlog": (bl, "new_backlog"), "backlog": (bl, "open_total"), "backlog_due": (bl, "open_due"),
        "backlog_deferred": (bl, "open_deferred"), "cancelled": (bl, "cancelled"),
        "released_lump": (bl, "released_lump"), "shipped_from_backlog": (bl, "shipped_from_backlog"),
    }
    for field, (df, col) in fields.items():
        for s, vals in _by_week(df, "sku", col, skus, weeks).items():
            series[s][field] = vals
    fate = bl.pivot(index="week", columns="sku", values="new_disposition").reindex(weeks).fillna("")
    limiting = alloc.assign(limiting_material=alloc["limiting_material"].fillna("")) \
        .pivot_table(index="week", columns="sku", values="limiting_material", aggfunc="first") \
        .reindex(index=weeks).fillna("")
    out = {}
    for s in skus:
        rec = master.loc[s]
        ser = series[s]
        nb = pd.Series(ser["new_backlog"]) if s in fate.columns else None
        ser["status"] = stock_status(pd.Series(ser["on_hand"]), pd.Series(ser["safety_stock"]),
                                     pd.Series(ser["excess"]), nb)
        if s in fate.columns:
            ser["fate"] = fate[s].tolist()
        if s in limiting.columns:
            ser["limiting"] = limiting[s].tolist()
        out[s] = {"name": rec["name"], "type": rec["type"], "make_or_buy": rec["make_or_buy"],
                  "source": rec["line_or_supplier"], "unit_cost": float(rec["unit_cost"]), "series": ser}
    return out


def _lines(ds: PilotDataset, weeks: list[int], events: pd.DataFrame | None) -> dict[str, Any]:
    cap = ds.table("tx_capacity")
    out = {}
    for line, g in cap.groupby("line"):
        g = g.set_index("week").reindex(weeks)
        installed, available, used = g["nominal_capacity"], g["available_capacity"], g["used"]
        overtime = g["overtime_capacity"] if "overtime_capacity" in g else available * 0
        before_ot = available - overtime                     # stoppages are judged before overtime
        util = (used / available.where(available > 0)).fillna(1.0)
        out[line] = {"role": _line_role(ds, line), "series": {
            "installed": _clean(installed), "available": _clean(available), "used": _clean(used),
            "utilization": _clean(util, 3), "overtime": _clean(overtime), "after_stoppage": _clean(before_ot),
            "status": line_status(used, available, installed, before_ot),
            "stoppage": _stoppage_labels(events, line, weeks),
        }}
    return out


def _line_role(ds: PilotDataset, line: str) -> str:
    lines = ds.table("mdm_lines").set_index("line")
    return str(lines.at[line, "role"]) if line in lines.index else ""


def _stoppage_labels(events: pd.DataFrame | None, line: str, weeks: list[int]) -> list[str]:
    labels = [""] * len(weeks)
    if events is None:
        return labels
    pos = {w: i for i, w in enumerate(weeks)}
    outages = events[(events["type"] == "line_outage") & events["description"].str.contains(line)]
    for e in outages.itertuples(index=False):
        label = e.description.split(":")[0].split(" [")[0]
        for w in range(int(e.week_start), int(e.week_end) + 1):
            if w in pos:
                labels[pos[w]] = label
    return labels


def _suppliers(ds: PilotDataset, weeks: list[int]) -> dict[str, Any]:
    master = ds.table("mdm_suppliers")
    master = master[master["supplies_sku"] != "-"]
    parts = master.groupby("supplier", sort=False)["supplies_sku"].agg(list)          # one row per part
    master = master.drop_duplicates("supplier").set_index("supplier")
    po = ds.table("tx_purchase_orders")
    gr = ds.table("tx_goods_receipts")
    quotes = ds.table("tx_supplier_quotes")
    cost = ds.table("mdm_skus").set_index("sku")["unit_cost"]
    gr = gr.assign(late=gr["week_received"] > gr["promised_week"], short=gr["qty_received"] < gr["qty_ordered"])
    out = {}
    for sup, rec in master.iterrows():
        p, g = po[po["supplier"] == sup], gr[gr["supplier"] == sup]
        placed = p.groupby("week_placed")["qty_ordered"].sum().reindex(weeks, fill_value=0)
        arrived = g.groupby("week_received")["qty_received"].sum().reindex(weeks, fill_value=0)
        bad = g[g["late"] | g["short"]].groupby("week_received").size().reindex(weeks, fill_value=0)
        q = quotes[quotes["supplier"] == sup].set_index("week")["quoted_lt_wk"].reindex(weeks).ffill().bfill()
        open_value, overdue = _open_orders(p, g, weeks, cost)
        requoted = q.diff().fillna(0) != 0
        out[sup] = {"name": rec["supplies_name"], "sku": parts[sup][0], "skus": parts[sup],
                    "master_lt": int(rec["nominal_lt_wk"]), "series": {
                        "placed": _clean(placed), "arrived": _clean(arrived), "late_or_short": _clean(bad),
                        "quoted_lt": _clean(q), "open_value": _clean(open_value), "overdue": _clean(overdue),
                        "status": supplier_status(bad, pd.Series(overdue), requoted.reset_index(drop=True)),
                    }}
    return out


def _open_orders(po: pd.DataFrame, gr: pd.DataFrame, weeks: list[int], unit_cost: pd.Series):
    rec = gr.set_index("po_id")["week_received"]
    w = np.asarray(weeks)
    value, overdue = np.zeros(len(w)), np.zeros(len(w))
    for o in po.itertuples(index=False):
        received = rec.get(o.po_id, np.inf)
        open_ = (w >= o.week_placed) & (w < received)
        value += open_ * o.qty_ordered * float(unit_cost[o.sku])
        overdue += open_ & (w > o.promised_week)
    return value, overdue


def _orders(ds: PilotDataset) -> list[list]:
    """[po_id, sku, supplier, placed, promised, received|null, qty_ordered, qty_received|null, expedited]."""
    po = ds.table("tx_purchase_orders")
    gr = ds.table("tx_goods_receipts").set_index("po_id")
    expedited = set(ds.table("tx_expedites")["po_id"]) if ds.has("tx_expedites") else set()
    rows = []
    for o in po.itertuples(index=False):
        got = o.po_id in gr.index
        rows.append([o.po_id, o.sku, o.supplier, int(o.week_placed), int(o.promised_week),
                     int(gr.at[o.po_id, "week_received"]) if got else None, int(o.qty_ordered),
                     int(gr.at[o.po_id, "qty_received"]) if got else None, o.po_id in expedited])
    return rows


POR_FIELDS = {"requirement": "req", "planned_start": "start", "planned_receipts": "rec",
              "projected_balance": "bal"}


def _plans(ds: PilotDataset, weeks: list[int]) -> dict[str, Any]:
    """Weekly plan snapshots (made week x lag) and the S&OP record, when the data has them.

    por[sku][field][i][lag-1]: the supply plan of record made at the end of weeks[i];
    dp[sku][i][lag-1]: the DP forecast made at the end of weeks[i].
    """
    if not ds.has("tx_supply_plan"):
        return {"por": None, "dp": None, "sop": None}
    sp = ds.table("tx_supply_plan")
    horizon = int(sp["lag"].max())
    por = {}
    for sku, g in sp.groupby("sku"):
        por[sku] = {short: _matrix(g, "week_made", col, weeks, horizon) for col, short in POR_FIELDS.items()}
    fc = ds.table("tx_forecast_snapshots")
    fc = fc[fc["lag"] <= horizon]
    dp = {sku: _matrix(g, "week_made", "forecast", weeks, horizon) for sku, g in fc.groupby("sku")}
    sop = {"cycles": [], "decisions": []}
    if ds.has("tx_sop_cycles"):
        sop["cycles"] = [[int(r.cycle_week), r.sku, float(r.unconstrained), float(r.consensus),
                          float(r.shortfall_before), float(r.shortfall_after), float(r.trimmed), float(r.raised)]
                         for r in ds.table("tx_sop_cycles").itertuples(index=False)]
    if ds.has("tx_sop_decisions"):
        sop["decisions"] = [[int(r.cycle_week), r.lever, r.target, float(r.quantity), int(r.first_week),
                             int(r.last_week), float(r.cost), r.reason]
                            for r in ds.table("tx_sop_decisions").itertuples(index=False)]
    return {"por": por, "dp": dp, "sop": sop, "horizon": horizon}


def _matrix(df: pd.DataFrame, made_col: str, value_col: str, weeks: list[int], horizon: int) -> list[list]:
    wide = df.pivot_table(index=made_col, columns="lag", values=value_col, aggfunc="sum")
    wide = wide.reindex(index=weeks, columns=range(1, horizon + 1))
    return [[None if pd.isna(v) else (int(v) if float(v).is_integer() else round(float(v), 1)) for v in row]
            for row in wide.to_numpy()]


def _expedites(ds: PilotDataset) -> list[list]:
    """[week, sku, supplier, qty_ordered, old_arrival, new_arrival, cost]."""
    if not ds.has("tx_expedites"):
        return []
    return [[int(e.week), e.sku, e.supplier, int(e.qty_ordered), int(e.old_arrival_week),
             int(e.new_arrival_week), float(e.cost)] for e in ds.table("tx_expedites").itertuples(index=False)]


def _events(events: pd.DataFrame | None) -> list[list]:
    if events is None:
        return []
    return [[int(e.week_start), int(e.week_end), e.type, EVENT_GROUPS.get(e.type, "other"), e.description]
            for e in events.itertuples(index=False)]


def _kpis(data: dict[str, Any], ds: PilotDataset, weeks: list[int]) -> dict[str, list]:
    skus = data["skus"]
    finished = [s for s, v in skus.items() if v["type"] == "finished"]
    demand = sum(np.asarray(skus[s]["series"]["demand"], float) for s in finished)
    short = sum(np.asarray(skus[s]["series"]["new_backlog"], float) for s in finished)
    forecast = sum(np.asarray(skus[s]["series"]["forecast"], float) for s in finished)
    abs_err = sum(np.abs(np.asarray(skus[s]["series"]["forecast"], float)
                         - np.asarray(skus[s]["series"]["demand"], float)) for s in finished)
    backlog = sum(np.asarray(skus[s]["series"]["backlog"], float) for s in finished)
    value = sum(np.asarray(v["series"]["on_hand"], float) * v["unit_cost"] for v in skus.values())
    out = {
        "fill_rate": _clean(np.where(demand > 0, 1 - short / np.maximum(demand, 1e-9), 1.0), 4),
        "backlog": _clean(backlog), "inventory_value": _clean(value, 0),
        "forecast_error": _clean(np.where(demand > 0, abs_err / np.maximum(demand, 1e-9), 0.0), 4),
        "forecast_total": _clean(forecast), "demand_total": _clean(demand),
        "otif_4wk": _clean(_trailing_otif(ds, weeks), 4),
    }
    for line, v in data["lines"].items():
        out[f"util_{line}"] = v["series"]["utilization"]
    return out


def _trailing_otif(ds: PilotDataset, weeks: list[int], window: int = 4) -> np.ndarray:
    """On-time-in-full share of orders received in the last `window` weeks (NaN-free)."""
    gr = ds.table("tx_goods_receipts")
    hits = gr.groupby("week_received")["otif_flag"].sum().reindex(weeks, fill_value=0)
    n = gr.groupby("week_received").size().reindex(weeks, fill_value=0)
    h, c = hits.rolling(window, min_periods=1).sum(), n.rolling(window, min_periods=1).sum()
    return (h / c.where(c > 0)).ffill().fillna(1.0).to_numpy()
