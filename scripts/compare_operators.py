"""Phase 5R experiments: (1) 5 vs 20 training histories, (2) with vs without the encoder.

    python scripts/compare_operators.py              # trains what is missing, reuses saved models
    python scripts/compare_operators.py --members 3

Setups (each trained as --members independent copies, compact-16 or features-only):
  20 histories: models in artifacts/operators/mlp/<variant>/member_k (fit_operators.py)
  5 histories:  seeds 0-4 only (scaler, training and early stopping), saved in
                artifacts/operators/compare_5seeds/<variant>/member_k
Every model is scored on the SAME validation rows (weeks 183-221), split into
  seen      seeds 0-4   (both setups trained on these histories' earlier weeks)
  unseen    seeds 5-19  (new histories for the 5-history models)
  disrupted all seeds, weeks inside a short shock window (outage, shortage, spike, ...)
Test weeks are not touched. Reports member mean +- std and the ensemble mean, in real units.
Writes artifacts/operators/compare_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_operators import _spec, build_tables, run_variant, variants  # noqa: E402

from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.encoder.config import load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.normalize import FeatureScaler, fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.operators.evaluate import average_predictions, unit_metrics  # noqa: E402
from hgwm.operators.history import OperatorTables  # noqa: E402
from hgwm.operators.train import TrainingData, predict  # noqa: E402

SMALL = [f"seed_{i}" for i in range(5)]
VARIANTS = ("compact-16", "features-only")
SHOCKS = {"supply_short", "unreliable", "line_outage", "execution_pause", "demand_spike", "demand_dip"}
# metric name -> (operator, key in unit_metrics); lower is better for all except AUC
METRICS = {
    "allocation units": ("allocation", "mae_units"),
    "allocation units, rationed": ("allocation", "rationed_mae_units"),
    "production units": ("production", "mae_units"),
    "yield units": ("yield", "mae_units"),
    "fill units": ("lead_time", "fill_mae_units"),
    "delay log loss": ("lead_time", "log_loss"),
    "P(late) Brier": ("lead_time", "p_late_brier"),
    "P(late) AUC (higher = better)": ("lead_time", "p_late_auc"),
}
BASELINES = {
    "allocation units": ("allocation", "baseline_proportional_mae_units"),
    "allocation units, rationed": ("allocation", "rationed_baseline_mae_units"),
    "production units": ("production", "baseline_mean_ratio_mae_units"),
    "yield units": ("yield", "baseline_sku_mean_mae_units"),
    "fill units": ("lead_time", "fill_baseline_full_mae_units"),
    "delay log loss": ("lead_time", "baseline_prior_log_loss"),
    "P(late) Brier": ("lead_time", "baseline_train_rate_brier"),
}


def shock_filter(names: list[str]):
    """Row filter: (dataset, week) inside a short shock window."""
    keys = set()
    for name in names:
        f = ROOT / "artifacts" / "splits" / f"{name}_events.csv"
        if f.exists():
            ev = pd.read_csv(f)
            for r in ev[ev["type"].isin(SHOCKS)].itertuples(index=False):
                keys.update((name, w) for w in range(int(r.week_start), int(r.week_end) + 1))
    return lambda df: np.array([(d, int(w)) in keys for d, w in zip(df["dataset"], df["week"])])


def subset(tables: OperatorTables, names: list[str]) -> OperatorTables:
    pick = lambda df: df[df["dataset"].isin(names)].reset_index(drop=True)   # noqa: E731
    return OperatorTables(pick(tables.allocation), pick(tables.production), pick(tables.yield_), pick(tables.lead_time))


def summarise(per_member: list[dict], ensemble: dict) -> dict:
    out = {}
    for label, (op, key) in METRICS.items():
        vals = np.array([m[op][key] for m in per_member], float)
        out[label] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "ensemble": float(ensemble[op][key])}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "operators"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    names = sorted((p.name for p in (ROOT / "data").glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    mcfg = load_model_config(ROOT / "config" / "model.yaml")
    tcfg = mcfg.operators
    splits = load_split_config(ROOT / "config" / "splits.yaml")
    tables, tensors, net = build_tables(names, out, rebuild=False)

    scaler20 = FeatureScaler.load(out / "scaler.json")
    scaler5 = fit_scaler(tensors[SMALL[0]], state_weeks_for_split(splits, "train"), mcfg.scaling,
                         extra=[tensors[n] for n in SMALL[1:]])
    data20 = TrainingData.build(tables, build_graph_bank(tensors, scaler20), net)
    data5 = TrainingData.build(subset(tables, SMALL), build_graph_bank({n: tensors[n] for n in SMALL}, scaler5), net)
    eval5 = TrainingData.build(tables, build_graph_bank(tensors, scaler5), net)   # all rows, 5-history scaling
    setups = {"20 histories": (data20, data20, out / "mlp"), "5 histories": (data5, eval5, out / "compare_5seeds")}

    unseen = set(names) - set(SMALL)
    slices = {"seen (seeds 0-4)": dict(datasets=set(SMALL)), "unseen (seeds 5-19)": dict(datasets=unseen),
              "disruption weeks (all)": dict(row_filter=shock_filter(names)), "all validation": {}}
    all_variants = variants(mcfg.encoder, tcfg.dropout)
    report = {"members": args.members, "shock_types": sorted(SHOCKS), "results": {}, "baselines": {}}
    for setup, (train_data, eval_data, root) in setups.items():
        for v in VARIANTS:
            enc = all_variants[v]
            spec = _spec(tensors[names[0]], enc, tcfg.hidden, tcfg.dropout)
            preds = []
            for k in range(args.members):
                model, *_ = run_variant(f"{v} [{setup}]", enc, spec, train_data, tcfg, k, root / v / f"member_{k}",
                                        reuse=True)
                preds.append(predict(model, eval_data, "validation"))
            mean = average_predictions(preds)
            for sl, kw in slices.items():
                per = [unit_metrics(eval_data, p, **kw) for p in preds]
                ens = unit_metrics(eval_data, mean, **kw)
                report["results"].setdefault(sl, {})[f"{v} | {setup}"] = summarise(per, ens)
                report["baselines"].setdefault(sl, {label: float(ens[op][key]) for label, (op, key) in BASELINES.items()})
                report["results"][sl][f"{v} | {setup}"]["rows"] = {
                    "allocation": per[0]["allocation"]["rows"], "rationed": per[0]["allocation"]["rationed_rows"],
                    "orders": per[0]["lead_time"]["orders"]}
    (out / "compare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for sl, res in report["results"].items():
        print(f"\n== {sl}  (baselines: " + ", ".join(f"{k} {v:.3f}" for k, v in report["baselines"][sl].items()) + ")")
        for setup, m in res.items():
            print(f"  {setup:34s} " + " | ".join(
                f"{label.split(' (')[0]} {x['mean']:.3f}±{x['std']:.3f} (ens {x['ensemble']:.3f})"
                for label, x in m.items() if label != "rows") + f" | rows {m['rows']}")
    print(f"\nWrote {out / 'compare_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
