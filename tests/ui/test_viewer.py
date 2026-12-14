"""Network viewer: exported numbers equal the source tables; status rules; weekly summaries; build."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from hgwm.data.loader import load_ground_truth
from hgwm.ui.export import export_dataset
from hgwm.ui.narrative import week_summaries
from hgwm.ui.status import line_status, stock_status, supplier_status

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def view(seed_ds):
    return export_dataset(seed_ds, "seed_0")


def _numeric_lists(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_lists(v, f"{path}.{k}")
    elif isinstance(obj, list) and obj and all(isinstance(x, (int, float)) for x in obj):
        yield path, obj


def test_every_week_present_and_finite(view):
    n = len(view["weeks"])
    assert view["weeks"] == list(range(1, 261)) and len(view["dates"]) == n and len(view["summary"]) == n
    for path, values in _numeric_lists({"skus": view["skus"], "lines": view["lines"],
                                        "suppliers": view["suppliers"], "kpi": view["kpi"]}):
        assert len(values) == n, path
        assert all(math.isfinite(v) for v in values), path
    json.dumps(view)                                         # serialisable


@pytest.mark.parametrize("week", [1, 31, 135, 182, 260])
def test_values_equal_source_tables(view, seed_ds, week):
    i = week - 1
    led = seed_ds.table("tx_ledger").set_index(["week", "sku"])
    dem = seed_ds.table("tx_demand").set_index(["week", "sku"])
    cap = seed_ds.table("tx_capacity").set_index(["week", "line"])
    bl = seed_ds.table("tx_backlog").set_index(["week", "sku"])
    for sku, v in view["skus"].items():
        s = v["series"]
        for field, col in (("on_hand", "closing"), ("receipts", "receipts"), ("consumed", "consumed"),
                           ("shipped", "shipped"), ("produced", "produced")):
            assert s[field][i] == led.loc[(week, sku), col], (sku, field)
    for sku in ("A", "B"):
        s = view["skus"][sku]["series"]
        assert s["demand"][i] == dem.loc[(week, sku), "actual"] and s["forecast"][i] == dem.loc[(week, sku), "forecast"]
        assert s["backlog"][i] == bl.loc[(week, sku), "open_total"]
    for line, v in view["lines"].items():
        assert v["series"]["available"][i] == cap.loc[(week, line), "available_capacity"]
        assert v["series"]["used"][i] == cap.loc[(week, line), "used"]


def test_flows_balance_with_the_ledger(view):
    """The map's edges carry exactly the ledger's flows."""
    skus, bom = view["skus"], view["bom"]
    for child in ("C", "D", "E", "F", "G"):
        uses = [(p, q) for c, p, q in bom if c == child]
        for i in range(len(view["weeks"])):
            edge_total = sum(skus[p]["series"]["started"][i] * q for p, q in uses)
            assert edge_total == skus[child]["series"]["consumed"][i], (child, i + 1)
    for sup, v in view["suppliers"].items():
        assert v["series"]["arrived"] == skus[v["sku"]]["series"]["receipts"], sup


def test_events_match_the_answer_key(view, seed_ds):
    truth = load_ground_truth(seed_ds.root)
    assert len(view["events"]) == len(truth)
    assert {e[2] for e in view["events"]} == set(truth["type"])
    diwali = view["lines"]["Line1"]["series"]["stoppage"][30]
    assert diwali.startswith("Diwali")


def test_status_rules():
    s = stock_status(pd.Series([0, 50, 100, 900, 120]), pd.Series([100] * 5), pd.Series([0, 0, 0, 500, 0]),
                     pd.Series([0, 0, 0, 0, 5]))
    assert s == ["short", "low", "ok", "excess", "short"]
    ln = line_status(pd.Series([100, 95, 99, 0, 60]), pd.Series([200, 100, 100, 0, 100]),
                     pd.Series([200, 100, 100, 100, 200]))
    assert ln == ["ok", "busy", "short", "stopped", "busy"]
    sup = supplier_status(pd.Series([1, 0, 0, 0]), pd.Series([0, 2, 0, 0]), pd.Series([False, False, True, False]))
    assert sup == ["late", "watch", "watch", "ok"]


def test_summaries_quote_the_page_numbers(view):
    from hgwm.ui.narrative import _rationing

    w31 = view["summary"][30]
    assert any("110 of 220" in t and "Diwali" in t for t in w31)
    assert all(1 <= len(s) <= 4 for s in view["summary"])
    a = view["skus"]["A"]["series"]
    cut = next(i for i, lim in enumerate(a["limiting"]) if lim and a["plan"][i] > a["allocated"][i])
    sentences = [s for _, _, s in _rationing(view, cut)]
    assert any(f"from {a['plan'][cut]:,.0f} planned to {a['allocated'][cut]:,.0f}" in s for s in sentences)


def test_quiet_week_sentence():
    data = {"weeks": [1], "skus": {"A": {"name": "Pump", "type": "finished", "series": {
        "forecast": [100], "demand": [105], "new_backlog": [0], "released_lump": [0], "cancelled": [0],
        "plan": [0], "allocated": [0]}}}, "lines": {}, "orders": [], "expedites": []}
    (only,) = week_summaries(data)
    assert len(only) == 1 and only[0].startswith("A steady week")


def test_build_embeds_data_within_budget(tmp_path):
    if not (ROOT / "data" / "seed_0" / "tx_backlog_opening.csv").exists():
        pytest.skip("synthetic seeds not generated")
    spec = importlib.util.spec_from_file_location("build_viewer", ROOT / "scripts" / "build_viewer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "viewer.html"
    mod.build(["seed_0", "seed_1"], ROOT / "ui" / "template.html", out)
    html = out.read_text(encoding="utf-8")
    assert mod.PLACEHOLDER not in html and out.stat().st_size < mod.SIZE_BUDGET_MB * 1e6
    blob = html.split('<script id="viewer-data" type="application/json">')[1].split("</script>")[0]
    payload = json.loads(blob.replace("<\\/", "</"))
    assert [s["data"]["name"] for s in payload["seeds"]] == ["seed_0", "seed_1"]


# --------------------------------------------------------------------------- plans vs actuals tab (Phase V2)

def test_plan_snapshots_equal_the_tables(view, seed_ds):
    sp = seed_ds.table("tx_supply_plan").set_index(["week_made", "lag", "sku"])
    fc = seed_ds.table("tx_forecast_snapshots").set_index(["week_made", "lag", "sku"])
    h = view["horizon"]
    assert h == 13
    for made, lag, sku in [(1, 1, "A"), (100, 4, "C"), (150, 13, "D"), (260, 8, "G"), (57, 2, "B")]:
        i = made - 1
        row = sp.loc[(made, lag, sku)]
        por = view["por"][sku]
        assert por["req"][i][lag - 1] == pytest.approx(row["requirement"], abs=0.05)
        assert por["start"][i][lag - 1] == pytest.approx(row["planned_start"], abs=0.05)
        assert por["rec"][i][lag - 1] == pytest.approx(row["planned_receipts"], abs=0.05)
        assert por["bal"][i][lag - 1] == pytest.approx(row["projected_balance"], abs=0.05)
    assert view["dp"]["A"][99][3] == fc.loc[(100, 4, "A"), "forecast"]


def test_sop_record_exported_and_summarised(view, seed_ds):
    dec = seed_ds.table("tx_sop_decisions")
    assert len(view["sop"]["decisions"]) == len(dec)
    assert len(view["sop"]["cycles"]) == len(seed_ds.table("tx_sop_cycles"))
    week = int(dec["cycle_week"].iloc[0])
    assert any(t.startswith("S&OP:") for t in view["summary"][week - 1])


def test_overtime_shown_separately_from_stoppages(view):
    line = view["lines"]["Line1"]["series"]
    ot = [i for i, v in enumerate(line["overtime"]) if v > 0]
    assert ot, "seed 0 has overtime on Line1"
    i = ot[0]
    assert line["available"][i] == line["after_stoppage"][i] + line["overtime"][i]
