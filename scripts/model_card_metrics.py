"""Training, validation and held-out scores of the frozen model copies (for the E1 write-up).

    python scripts/model_card_metrics.py

Scores every copy of the two frozen learned models, as they are used in E1:
  hgwm           artifacts/outlook_6g_pretrain_late_only/mlp/snapshot_full/member_0..4
  features_only  artifacts/operators_6f_v31_late_only/mlp/features-only/member_0..4
on three row sets: train (seeds 0-2, weeks 2-182), validation (seeds 0-2, weeks 183-221) and
held-out (seeds 3-7, never trained on). Per copy and for the 5-copy average:
  loss      the training loss per operator, relative to its baseline (1.0 = baseline; lower is better)
  accuracy  unit errors: allocation, production, yield and fill (mean absolute error in units), next to
            their simple baselines
The supplier-delay head is scored with early = on time, as it was retrained (artifacts/delay_refit).
Writes artifacts/model_card/operator_metrics.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from encoder_value import HOLDOUT  # noqa: E402
from refit_delay import SOURCES, SUFFIX, build_data, head_output, score  # noqa: E402

from hgwm.operators.evaluate import average_predictions, unit_metrics  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402
from hgwm.operators.train import evaluate, predict  # noqa: E402

MEMBERS = 5
SPLITS = {"train": "train", "validation": "validation", "held_out": HOLDOUT}
OUT = ROOT / "artifacts" / "model_card"


def accuracy(m: dict) -> dict:
    """Unit errors of one prediction set, next to their baselines."""
    lt = m["lead_time"]
    return {
        "allocation_mae_units": m["allocation"]["mae_units"],
        "allocation_baseline_mae_units": m["allocation"]["baseline_proportional_mae_units"],
        "production_mae_units": m["production"]["mae_units"],
        "production_baseline_mae_units": m["production"]["baseline_mean_ratio_mae_units"],
        "yield_mae_units": m["yield"]["mae_units"],
        "yield_baseline_mae_units": m["yield"]["baseline_sku_mean_mae_units"],
        "fill_mae_units": lt["fill_mae_units"],
        "fill_baseline_mae_units": lt["fill_baseline_full_mae_units"],
    }


def delay_scores(probs_fill: list, data, split: str) -> dict:
    r = data.rows["lead_time"]
    s = score(*probs_fill, r, r.index(split))
    return {"delay_log_loss": s["log_loss"], "delay_auc_late": s["auc_late"],
            "delay_late_predicted": s["late_predicted"], "delay_late_actual": s["late_actual"]}


def score_model(name: str, data) -> list[dict]:
    folder, variant = SOURCES[name]
    rows: list[dict] = []
    preds = {s: [] for s in SPLITS}
    heads = {s: [] for s in SPLITS}
    for k in range(MEMBERS):
        model, _ = load_operator_model(ROOT / "artifacts" / (folder + SUFFIX) / "mlp" / variant / f"member_{k}")
        for label, split in SPLITS.items():
            loss = {f"loss_{h}": v for h, v in evaluate(model, data, split).items()
                    if h in ("allocation", "production", "yield", "fill")}
            p = predict(model, data, split)
            o = head_output(model, data, data.rows["lead_time"].index(split))
            preds[label].append(p)
            heads[label].append(o)
            rows.append({"model": name, "copy": k, "split": label, **loss,
                         **accuracy(unit_metrics(data, p)), **delay_scores(list(o), data, split)})
        print(f"  {name} copy {k} scored", flush=True)
    for label, split in SPLITS.items():
        mean = [sum(o[i] for o in heads[label]) / MEMBERS for i in (0, 1)]
        rows.append({"model": name, "copy": "average", "split": label,
                     **accuracy(unit_metrics(data, average_predictions(preds[label]))),
                     **delay_scores(mean, data, split)})
    return rows


def main() -> int:
    data = build_data()
    rows = []
    for name in SOURCES:
        rows += score_model(name, data[name])
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "operator_metrics.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"Wrote {OUT / 'operator_metrics.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
