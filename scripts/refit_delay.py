"""Retrain the supplier-delay operator of every copy: early = on time, each order counted once.

    python scripts/refit_delay.py            # HGWM and features-only, 5 copies each

Trains on seeds 0-2 weeks 2-182, stops on weeks 183-221. Seeds 3-7 are scored only.
The source folders are not changed. Writes <src>_late_only/ (all copies, scalers), and
artifacts/delay_refit/: scores.csv (old and new, both scored with early = on time), history.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from encoder_value import HOLDOUT, mark_holdout  # noqa: E402
from fit_operators import build_tables  # noqa: E402
from outlook_6g import build_inputs, snapshot_bank  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.encoder.config import load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.operators.conditions import physics_bank  # noqa: E402
from hgwm.operators.delay_refit import ON_TIME, encode_rows, late_only_class, merge_early, refit_delay  # noqa: E402
from hgwm.operators.model import load_operator_model, save_operator_model  # noqa: E402
from hgwm.operators.train import TrainingData  # noqa: E402

TRAIN = ["seed_0", "seed_1", "seed_2"]
SOURCES = {"hgwm": ("outlook_6g_pretrain", "snapshot_full"), "features_only": ("operators_6f_v31", "features-only")}
SUFFIX = "_late_only"
OUT = ROOT / "artifacts" / "delay_refit"


def score(probs: np.ndarray, fill: np.ndarray, r, idx) -> dict:
    """Delay scores with early counted as on time, and the fill error."""
    p, cls = merge_early(probs), late_only_class(r.delay_class[idx]).numpy()
    late, p_late = cls > ON_TIME, p[:, ON_TIME + 1:].sum(-1)
    w = r.weight[idx].numpy()
    return {"orders": len(cls), "log_loss": float(-np.log(np.clip(p[np.arange(len(cls)), cls], 1e-9, 1)).mean()),
            "auc_late": float(roc_auc_score(late, p_late)), "late_predicted": float(p_late.mean()),
            "late_actual": float(late.mean()),
            "fill_mae": float((w * np.abs(fill - r.target[idx].numpy())).sum() / w.sum())}


@torch.no_grad()
def head_output(model, data, idx) -> tuple[np.ndarray, np.ndarray]:
    p, f = model.heads.lead_time(encode_rows(model, data, idx), data.rows["lead_time"].features[idx])
    return p.numpy(), f.numpy()


def refit_source(name: str, data: TrainingData, cfg, members: int) -> tuple[list[dict], dict]:
    folder, variant = SOURCES[name]
    src, dst = ROOT / "artifacts" / folder, ROOT / "artifacts" / (folder + SUFFIX)
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*scaler*.json"):
        shutil.copy2(f, dst / f.name)
    r, rows, hist = data.rows["lead_time"], [], {}
    outputs: dict[tuple[str, str], list] = {}
    for k in range(members):
        old, spec = load_operator_model(src / "mlp" / variant / f"member_{k}")
        res = refit_delay(old, data, cfg, seed=k)
        save_operator_model(res.model, dst / "mlp" / variant / f"member_{k}",
                            {**spec, "delay_refit": {"early": "on time", "late_weight": 1,
                                                     "best_epoch": res.best_epoch, "source": folder}})
        hist[f"member_{k}"] = res.history
        print(f"  {name} copy {k}: best epoch {res.best_epoch}, val delay "
              f"{res.history[res.best_epoch - 1]['val_delay']:.4f}", flush=True)
        for split in ("train", "validation", HOLDOUT):
            for version, m in (("old", old), ("new", res.model)):
                o = head_output(m, data, r.index(split))
                outputs.setdefault((split, version), []).append(o)
                rows.append({"model": name, "copy": k, "split": split, "version": version, **score(*o, r, r.index(split))})
    for (split, version), o in outputs.items():
        mean = [np.mean([x[i] for x in o], axis=0) for i in (0, 1)]
        rows.append({"model": name, "copy": "average", "split": split, "version": version,
                     **score(*mean, r, r.index(split))})
    return rows, hist


def build_data() -> dict[str, TrainingData]:
    """Training rows of both models (all 8 datasets; seeds 3-7 marked held out), as they were trained."""
    data_root = ROOT / "data_large"
    names = [f"seed_{k}" for k in range(8)]
    mcfg, splits = load_model_config(ROOT / "config" / "model.yaml"), load_split_config(ROOT / "config" / "splits.yaml")
    tables, tensors, net = build_tables(names, ROOT / "artifacts" / "operators_6f_v31", False, data_root=data_root)
    tables = mark_holdout(tables, set(names) - set(TRAIN))
    OUT.mkdir(parents=True, exist_ok=True)
    scaler = fit_scaler(tensors[TRAIN[0]], state_weeks_for_split(splits, "train"), mcfg.scaling,
                        extra=[tensors[n] for n in TRAIN[1:]])
    rich, bank = build_inputs(names, tensors, data_root, TRAIN, splits, mcfg, OUT / "scalers_check", "compact")
    for f in ("scaler_world.json", "condition_scaler.json"):
        if (OUT / "scalers_check" / f).read_bytes() != (ROOT / "artifacts" / SOURCES["hgwm"][0] / f).read_bytes():
            raise SystemExit(f"{f} differs from the one the copies were trained with")
    bank = snapshot_bank(physics_bank(tables.allocation, bank, net), next(iter(rich.values())).feature_names)
    return {"hgwm": TrainingData.build(tables, bank, net),
            "features_only": TrainingData.build(tables, build_graph_bank(tensors, scaler), net)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", type=int, default=5)
    args = ap.parse_args(argv)
    data = build_data()
    rows, hist = [], {}
    for name in SOURCES:
        got, hist[name] = refit_source(name, data[name], mcfg.operators, args.members)
        rows += got
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scores.csv", index=False)
    (OUT / "history.json").write_text(json.dumps(hist), encoding="utf-8")
    print(table[table["copy"] == "average"].drop(columns="copy").round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
