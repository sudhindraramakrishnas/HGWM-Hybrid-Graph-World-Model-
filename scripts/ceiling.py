"""Phase 6E test B: how far each model is from the best possible score.

    python scripts/ceiling.py                                    # current models, validation weeks
    python scripts/ceiling.py --models artifacts/operators_6e --holdout 5 --split holdout --label A

The generator is re-run with its diagnostics trace (hgwm.diagnostics.ceiling) to get, for
every operator row, the best prediction any model could make. Each model ensemble's error
is then placed between that ceiling and the fixed baseline:

    headroom left = (model - ceiling) / (baseline - ceiling)
    0% = as good as possible on this data; 100% = no better than the baseline.

Ceiling tables are cached per dataset in artifacts/diagnostics/ceiling/<data>/.
Writes artifacts/diagnostics/ceiling_<label>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from encoder_value import mark_holdout, record_on_suppliers  # noqa: E402
from fit_operators import build_tables  # noqa: E402

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.diagnostics.ceiling import CeilingTables, ceiling_tables  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.normalize import FeatureScaler  # noqa: E402
from hgwm.operators.evaluate import average_predictions  # noqa: E402
from hgwm.operators.heads import DELAY_CLASSES  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402
from hgwm.operators.train import TrainingData, predict  # noqa: E402

PARTS = ("lead_time", "allocation", "production", "yield_")
EPS = 1e-9


def cached_ceiling(name: str, cfg, calib, cache: Path) -> CeilingTables:
    files = {p: cache / f"{name}_{p.rstrip('_')}.parquet" for p in PARTS}
    if all(f.exists() for f in files.values()):
        return CeilingTables(*(pd.read_parquet(files[p]) for p in PARTS))
    t = ceiling_tables(cfg, calib, int(name.split("_")[1]))
    cache.mkdir(parents=True, exist_ok=True)
    for p in PARTS:
        getattr(t, p).to_parquet(files[p], index=False)
    print(f"  ceiling: {name}", flush=True)
    return t


def stack_ceiling(names, cfg, calib, cache: Path) -> CeilingTables:
    per = {n: cached_ceiling(n, cfg, calib, cache) for n in names}
    return CeilingTables(*(pd.concat([getattr(t, p).assign(dataset=n) for n, t in per.items()], ignore_index=True)
                           for p in PARTS))


def _rows(data: TrainingData, name: str, rows: np.ndarray) -> pd.DataFrame:
    return data.rows[name].frame.iloc[rows].reset_index(drop=True)


def _headroom(model: float, base: float, ceil: float) -> float:
    return float((model - ceil) / (base - ceil)) if base - ceil > EPS else float("nan")


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float)))) if len(a) else float("nan")


def score(data: TrainingData, preds: dict, ceil: CeilingTables, keep_datasets: set[str] | None) -> dict:
    out = {}
    pick = (lambda df: df["dataset"].isin(keep_datasets).to_numpy()) if keep_datasets else \
        (lambda df: np.ones(len(df), bool))

    # allocation (units)
    a = _rows(data, "allocation", preds["allocation"]["rows"]).assign(pred=preds["allocation"]["pred"])
    a = a[pick(a)].merge(ceil.allocation, on=["dataset", "week", "sku"], how="inner")
    cut = ((a["granted_share"] < 1) | (a["proportional_share"] < 1)).to_numpy()
    for label, mask in (("allocation", np.ones(len(a), bool)), ("allocation, rationed", cut)):
        g = a[mask]
        model, base = _mae(g["pred"] * g["plan"], g["allocated"]), _mae(g["proportional_share"] * g["plan"], g["allocated"])
        known = _mae(g["alloc_known_median"], g["allocated"])
        out[label] = {"rows": int(len(g)), "model": model, "baseline": base,
                      "ceiling_full_information": _mae(g["alloc_true_rule"], g["allocated"]),
                      "ceiling_priority_unknown": known, "headroom_vs_priority_unknown": _headroom(model, base, known)}

    # production / yield (units)
    p = _rows(data, "production", preds["production"]["rows"]).assign(pred=preds["production"]["pred"])
    p = p[pick(p)].merge(ceil.production, on=["dataset", "week", "sku"], how="inner")
    train = data.rows["production"].frame[data.rows["production"].split == "train"]
    mean_r = float((train["throughput"] * train["allocated"]).sum() / train["allocated"].sum())
    model, base, best = (_mae(p["pred"] * p["allocated"], p["started"]), _mae(mean_r * p["allocated"], p["started"]),
                         _mae(p["started_best"], p["started"]))
    out["production"] = {"rows": int(len(p)), "model": model, "baseline": base, "ceiling": best,
                         "headroom": _headroom(model, base, best)}
    y = _rows(data, "yield", preds["yield"]["rows"]).assign(pred=preds["yield"]["pred"])
    y = y[pick(y)].merge(ceil.yield_, on=["dataset", "week", "sku"], how="inner")
    per_sku = data.rows["yield"].frame[data.rows["yield"].split == "train"].groupby("sku")["yield"].mean()
    model, base, best = (_mae(y["pred"] * y["started"], y["good"]), _mae(y["sku"].map(per_sku) * y["started"], y["good"]),
                         _mae(y["good_best"], y["good"]))
    out["yield"] = {"rows": int(len(y)), "model": model, "baseline": base, "ceiling": best,
                    "headroom": _headroom(model, base, best)}

    # lead time: delay class probabilities and fill
    lt = _rows(data, "lead_time", preds["lead_time"]["rows"])
    probs, fill = preds["lead_time"]["probs"], preds["lead_time"]["fill"]
    keep = pick(lt)
    lt = lt[keep].reset_index(drop=True).assign(_i=np.arange(int(keep.sum())))
    probs, fill = probs[keep], fill[keep]
    m = lt.merge(ceil.lead_time, on=["dataset", "po_id"], how="inner")
    probs, fill = probs[m["_i"].to_numpy()], fill[m["_i"].to_numpy()]
    truth = m[[f"p_class_{d}" for d in DELAY_CLASSES]].to_numpy()
    cls = np.clip(np.rint(m["delay"].to_numpy(float)), DELAY_CLASSES[0], DELAY_CLASSES[-1]).astype(int) - DELAY_CLASSES[0]
    tr = data.rows["lead_time"].frame[data.rows["lead_time"].split == "train"]
    freq = np.bincount(np.clip(np.rint(tr["delay"]), DELAY_CLASSES[0], DELAY_CLASSES[-1]).astype(int) - DELAY_CLASSES[0],
                       minlength=len(DELAY_CLASSES)) + 0.5
    prior = np.broadcast_to(freq / freq.sum(), truth.shape)
    late = (m["delay"].to_numpy(float) > 0).astype(float)
    i_late = DELAY_CLASSES.index(1)

    def ll(P):
        return float(-np.mean(np.log(P[np.arange(len(cls)), cls] + EPS)))

    def brier(P):
        return float(np.mean((P[:, i_late:].sum(1) - late) ** 2))

    def auc(P):
        return float(roc_auc_score(late, P[:, i_late:].sum(1))) if 0 < late.sum() < len(late) else float("nan")
    out["delay"] = {"orders": int(len(m)), "late_share": float(late.mean()),
                    "log_loss": {"model": ll(probs), "baseline_prior": ll(prior), "ceiling_truth": ll(truth),
                                 "headroom": _headroom(ll(probs), ll(prior), ll(truth))},
                    "p_late_brier": {"model": brier(probs), "baseline_prior": brier(prior), "ceiling_truth": brier(truth),
                                     "headroom": _headroom(brier(probs), brier(prior), brier(truth))},
                    "p_late_auc": {"model": auc(probs), "ceiling_truth": auc(truth)}}
    q = m["qty_ordered"].to_numpy(float)
    model, base, best = (_mae(fill * q, m["fill"] * q), _mae(q, m["fill"] * q), _mae(m["fill_best"] * q, m["fill"] * q))
    out["fill"] = {"orders": int(len(m)), "model": model, "baseline": base, "ceiling": best,
                   "headroom": _headroom(model, base, best)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=str(ROOT / "artifacts" / "operators"),
                    help="folder with table_*.parquet, scaler.json and mlp/<variant>/member_k")
    ap.add_argument("--variants", nargs="*", default=["compact-16", "features-only"])
    ap.add_argument("--split", default="validation")
    ap.add_argument("--datasets", nargs="*", help="score only these datasets (default: all in the tables)")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--config", default=str(ROOT / "config" / "data_gen.yaml"))
    ap.add_argument("--label", default="with_leak")
    ap.add_argument("--holdout", type=int, default=0, help="mark the last N histories as held out (6E)")
    args = ap.parse_args(argv)
    models = Path(args.models)
    data_root = ROOT / args.data_root
    names = sorted((p.name for p in data_root.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    cfg = load_generator_config(args.config)
    calib = load_calibration(ROOT / "config" / "shakti_calibration.yaml", cfg.demand.growth_bounds,
                             cfg.demand.residual_damping)
    ceil = stack_ceiling(names, cfg, calib, ROOT / "artifacts" / "diagnostics" / "ceiling" / args.data_root)
    tables, tensors, net = build_tables(names, models, rebuild=False, data_root=data_root)
    if any(v.startswith("spec-") for v in args.variants):
        tensors = record_on_suppliers(tensors, data_root)
    if args.holdout:
        tables = mark_holdout(tables, set(names[-args.holdout:]))
    scaler = FeatureScaler.load(models / "scaler.json")
    bank = build_graph_bank(tensors, scaler)
    data = TrainingData.build(tables, bank, net)
    keep = set(args.datasets) if args.datasets else None
    report = {"label": args.label, "split": args.split, "datasets": sorted(keep) if keep else names, "variants": {}}
    for v in args.variants:
        dirs = sorted((models / "mlp" / v).glob("member_*"))
        if not dirs:
            print(f"  {v}: no members under {models / 'mlp' / v}, skipped")
            continue
        preds = []
        for d in dirs:
            model, spec = load_operator_model(d)
            use = data
            if spec.get("shuffled_edges"):                 # test D: score on the graph it was trained on
                edges = {tuple(k.split("|")): torch.tensor(v, dtype=torch.long) for k, v in spec["edge_index"].items()}
                use = TrainingData.build(tables, replace(bank, edge_index=edges), net)
            preds.append(predict(model, use, args.split))
        report["variants"][v] = {"members": len(dirs), **score(data, average_predictions(preds), ceil, keep)}
    out = ROOT / "artifacts" / "diagnostics" / f"ceiling_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for v, r in report["variants"].items():
        print(f"\n== {v} ({r['members']} members)")
        for k, x in r.items():
            if isinstance(x, dict):
                print(f"  {k}: " + json.dumps(x, default=lambda o: round(o, 4)))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
