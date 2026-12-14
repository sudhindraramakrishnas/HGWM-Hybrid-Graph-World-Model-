"""Phase 0e.6: realism checks for a generated data folder.

    python scripts/realism_report.py --data-root data_large
    python scripts/realism_report.py --data-root data --seeds 0 1 2      # 7-item reference

Per seed: line utilisation (mean, 95th percentile, weeks >= 98%), pump fill rate, realised
supplier OTIF, 1-week forecast accuracy, the share of allocation rows cut by a material
(rationing), and which shared parts / lines / suppliers actually bind (a line binds when the plan made in a week sees load above capacity 1-4 weeks ahead). Writes
artifacts/diagnostics/realism_<data-root>.json and prints a table against the targets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import load_dataset

TARGETS = {   # name -> (low, high); None = no bound
    "util_peak_p95": (0.85, 0.97),
    "fill_rate": (0.90, 0.97),
    "supplier_otif": (0.75, 0.90),
    "forecast_accuracy_1wk": (0.50, 0.70),
    "rationed_share": (0.10, None),
}


def seed_report(root: Path) -> dict:
    ds = load_dataset(root)
    cap = ds.table("tx_capacity")
    cap = cap.assign(util=cap["used"] / cap["available_capacity"].where(cap["available_capacity"] > 0))
    lp = ds.table("tx_supply_plan_lines")
    cut = lp[(lp["lag"] <= 4) & (lp["unmet_load"] > 0)].groupby("line")["week_made"].nunique()
    lines = {line: {"mean": round(float(g["util"].mean()), 3), "p95": round(float(g["util"].quantile(0.95)), 3),
                    "weeks_load_cut": int(cut.get(line, 0))} for line, g in cap.groupby("line")}
    bl = ds.table("tx_backlog")
    fill = 1 - bl["new_backlog"].sum() / bl["demand"].sum()
    gr = ds.table("tx_goods_receipts")
    otif = gr.groupby("supplier")["otif_flag"].mean().round(3).to_dict()
    dem = ds.table("tx_demand")
    acc = {s: round(float(1 - (g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum()), 3)
           for s, g in dem.groupby("sku")}
    alloc = ds.table("tx_allocation")
    asked = alloc[alloc["requested"] > 0]
    material = asked["limiting_material"].fillna("").replace("capacity", "")
    rationed = asked[(asked["allocated"] < asked["requested"]) & (material != "")]
    binds = rationed["limiting_material"].value_counts().to_dict()
    skus = ds.table("mdm_skus").set_index("sku")
    bom = ds.table("mdm_bom")
    users = bom.groupby("child_sku")["parent_sku"].nunique()
    shared = sorted(users[users > 1].index)
    sup = ds.table("mdm_suppliers")
    sup = sup[sup["supplies_sku"] != "-"]
    multi = sup.groupby("supplier")["supplies_sku"].agg(list)
    multi = {k: v for k, v in multi.items() if len(v) > 1}
    return {
        "lines": lines,
        "util_peak_p95": round(float(np.mean([v["p95"] for v in lines.values()])), 3),
        "fill_rate": round(float(fill), 4),
        "supplier_otif_by_supplier": otif,
        "supplier_otif": round(float(gr["otif_flag"].mean()), 3),
        "forecast_accuracy_by_sku": acc,
        "forecast_accuracy_1wk": round(float(np.mean(list(acc.values()))), 3),
        "rationed_share": round(len(rationed) / max(len(asked), 1), 4),
        "rationed_rows": len(rationed),
        "binding_materials": {k: int(v) for k, v in binds.items()},
        "shared_parts": shared,
        "shared_parts_never_binding": [p for p in shared if p not in binds],
        "lines_never_binding": [k for k, v in lines.items() if v["weeks_load_cut"] == 0],
        "multi_part_suppliers": multi,
        "items": len(skus), "finished": int((skus["type"] == "finished").sum()),
    }


def check(rep: dict) -> dict[str, bool]:
    out = {}
    for name, (lo, hi) in TARGETS.items():
        v = rep[name]
        out[name] = (lo is None or v >= lo) and (hi is None or v <= hi)
    out["every_shared_part_binds"] = not rep["shared_parts_never_binding"]
    out["every_line_binds"] = not rep["lines_never_binding"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data_large")
    ap.add_argument("--seeds", nargs="*", type=int)
    args = ap.parse_args(argv)
    base = Path(args.data_root) if Path(args.data_root).is_absolute() else ROOT / args.data_root
    names = sorted((p.name for p in base.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    if args.seeds:
        names = [n for n in names if int(n.split("_")[1]) in set(args.seeds)]
    report = {n: seed_report(base / n) for n in names}
    passed = {n: check(r) for n, r in report.items()}
    out = ROOT / "artifacts" / "diagnostics" / f"realism_{base.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"targets": TARGETS, "seeds": report, "checks": passed}, indent=2), encoding="utf-8")
    cols = list(TARGETS) + ["every_shared_part_binds", "every_line_binds"]
    print("seed      " + " | ".join(f"{c[:18]:>18}" for c in cols))
    for n, r in report.items():
        cells = [f"{r[c]:>18}" if c in r else f"{passed[n][c]!s:>18}" for c in cols]
        print(f"{n:<9} " + " | ".join(cells))
        print(f"          lines {r['lines']}")
        print(f"          binding {r['binding_materials']}  never: {r['shared_parts_never_binding']}")
        print(f"          OTIF {r['supplier_otif_by_supplier']}")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
