"""'What happened this week': 3-4 plain sentences picked from the biggest deviations.

Works on the exported viewer data, so every number quoted is one the page shows.
Each candidate sentence gets a score; the highest-scoring ones are kept, in a
fixed reading order (customers -> production -> suppliers).
"""
from __future__ import annotations

from typing import Any

MAX_SENTENCES = 4
DEMAND_SURPRISE = 0.25          # |actual - forecast| / forecast worth mentioning
_ORDER = ("customer", "line", "production", "supplier", "plan")
_LEVER_TEXT = {
    "trim": "trimmed the {t} consensus by {q:,.0f} units (supply cannot cover it)",
    "raise": "raised the {t} consensus by {q:,.0f} units to build ahead",
    "overtime": "added {q:,.0f} units/week of overtime on {t} for weeks {a}-{b}",
    "expedite": "expedited {q:,.0f} {t} to arrive in week {a}",
    "reallocate": "gave {t} first call on scarce materials until week {b}",
}


def week_summaries(data: dict[str, Any]) -> list[list[str]]:
    return [_week(data, i) for i in range(len(data["weeks"]))]


def _week(data: dict[str, Any], i: int) -> list[str]:
    cands: list[tuple[float, str, str]] = []          # (score, section, sentence)
    for fn in (_demand, _shortfall, _lumps_and_cancels, _lines, _rationing, _suppliers, _expedites, _sop):
        cands += fn(data, i)
    if not cands:
        return [_quiet(data, i)]
    top = sorted(cands, key=lambda c: -c[0])[:MAX_SENTENCES]
    return [s for _, _, s in sorted(top, key=lambda c: _ORDER.index(c[1]))]


def _finished(data):
    return [(s, v) for s, v in data["skus"].items() if v["type"] == "finished"]


def _demand(data, i):
    out = []
    for s, v in _finished(data):
        f, a = v["series"]["forecast"][i], v["series"]["demand"][i]
        if f > 0 and abs(a - f) / f >= DEMAND_SURPRISE:
            dev = (a - f) / f
            out.append((abs(dev), "customer",
                        f"{v['name']} ({s}) demand was {a:,.0f} against a forecast of {f:,.0f} ({dev:+.0%})."))
    return out


def _shortfall(data, i):
    out = []
    fates = {"on_time": "will ship as soon as stock allows",
             "lump": "the customer will take it in one delivery at the quarter end",
             "cancel": "the customer may cancel"}
    for s, v in _finished(data):
        ser = v["series"]
        short = ser["new_backlog"][i]
        if short > 0:
            share = short / max(ser["demand"][i], 1)
            fate = fates.get(ser.get("fate", [""] * (i + 1))[i], "")
            out.append((2 + share, "customer",
                        f"{short:,.0f} units of {s} could not ship from stock" + (f"; {fate}." if fate else ".")))
    return out


def _lumps_and_cancels(data, i):
    out = []
    for s, v in _finished(data):
        ser = v["series"]
        if ser["released_lump"][i] > 0:
            out.append((1.5, "customer", f"Quarter end: {ser['released_lump'][i]:,.0f} units of deferred "
                                         f"{s} backlog were released for delivery."))
        if ser["cancelled"][i] > 0:
            out.append((1.8, "customer", f"{ser['cancelled'][i]:,.0f} units of {s} demand were lost "
                                         "(customers cancelled or bought elsewhere)."))
    return out


def _lines(data, i):
    out = []
    for line, v in data["lines"].items():
        ser = v["series"]
        inst, util = ser["installed"][i], ser["utilization"][i]
        avail = ser.get("after_stoppage", ser["available"])[i]
        overtime = ser.get("overtime", [0] * (i + 1))[i]
        if avail < inst:
            label = ser["stoppage"][i] or "stoppage"
            out.append((2.5, "line", f"{line} had {avail:,.0f} of {inst:,.0f} units of capacity ({label})."))
        elif util >= 0.90:
            out.append((1 + util, "line", f"{line} ran at {util:.0%} of its capacity."))
        if overtime > 0:
            out.append((1.4, "line", f"{line} worked overtime (+{overtime:,.0f} units of capacity, an S&OP decision)."))
    return out


def _rationing(data, i):
    out = []
    for s, v in data["skus"].items():
        ser = v["series"]
        lim = ser.get("limiting", [""] * (i + 1))[i]
        if lim and ser["plan"][i] > ser["allocated"][i]:
            what = "line capacity" if lim == "capacity" else f"a shortage of {data['skus'][lim]['name'].lower()}s ({lim})"
            out.append((1.6, "production", f"{s} production was cut from {ser['plan'][i]:,.0f} planned to "
                                           f"{ser['allocated'][i]:,.0f} by {what}."))
    return out


def _suppliers(data, i):
    week = data["weeks"][i]
    out = []
    for o in data["orders"]:
        po_id, sku, sup, placed, promised, received, qty, got, _ = o
        if received != week:
            continue
        late, short = received - promised, (got or 0) < qty
        name = data["skus"][sku]["name"].lower()
        if late > 0:
            out.append((1.2 + late / 4, "supplier",
                        f"{sup} delivered {got:,} {name} units {late} week{'s' if late > 1 else ''} late."))
        elif short:
            out.append((1.1, "supplier", f"{sup} delivered only {got:,} of {qty:,} {name} units ordered."))
    return out


def _expedites(data, i):
    week = data["weeks"][i]
    return [(1.3, "supplier", f"An order of {qty:,} {data['skus'][sku]['name'].lower()} units from {sup} was "
                              f"expedited to arrive in week {new} instead of {old} (cost {cost:,.0f}).")
            for t, sku, sup, qty, old, new, cost in data["expedites"] if t == week]


def _sop(data, i):
    """One sentence for the month's S&OP decisions (cycle weeks only)."""
    sop = data.get("sop") or {}
    week = data["weeks"][i]
    acts = [d for d in sop.get("decisions", []) if d[0] == week]
    if not acts:
        return []
    parts = [_LEVER_TEXT[lever].format(t=target, q=qty, a=first, b=last)
             for _, lever, target, qty, first, last, _cost, _reason in acts if lever in _LEVER_TEXT]
    return [(1.9, "plan", "S&OP: " + "; ".join(parts[:3]) + ("." if len(parts) <= 3 else f"; and {len(parts) - 3} more."))]


def _quiet(data, i):
    return ("A steady week: demand close to forecast, no shortfalls, lines below 90% "
            "and no late deliveries.")
