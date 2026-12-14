"""Operator errors in real units against fixed baselines (Phase 5 sanity-fit tables).

  allocation   units allocated     vs the proportional rule (all rows, and rationed rows)
  production   units started       vs the mean throughput
  yield        good units          vs the per-SKU mean yield
  lead time    weeks (most likely delay) vs the quote; plus how well P(late) ranks and is
               calibrated: AUC, Brier score vs the train late rate, log loss vs class frequencies
  fill         units received      vs "delivers in full"
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hgwm.operators.heads import DELAY_CLASSES
from hgwm.operators.train import TrainingData


def mae(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


RowFilter = Callable[[pd.DataFrame], np.ndarray]     # operator rows -> boolean mask


def _frame(data: TrainingData, name: str, pred: dict, datasets: set[str] | None,
           row_filter: RowFilter | None = None) -> tuple[pd.DataFrame, dict]:
    df = data.rows[name].frame.iloc[pred["rows"]].reset_index(drop=True)
    keep = df["dataset"].isin(datasets).to_numpy() if datasets else np.ones(len(df), bool)
    if row_filter is not None:
        keep &= np.asarray(row_filter(df), bool)
    return df[keep].reset_index(drop=True), {k: v[keep] for k, v in pred.items() if k != "rows"}


def unit_metrics(data: TrainingData, preds: dict, datasets: set[str] | None = None,
                 row_filter: RowFilter | None = None) -> dict:
    """`preds` = train.predict(...) output (or an ensemble average of it); optionally a subset of rows."""
    out = {}
    train = {n: r.frame[r.split == "train"] for n, r in data.rows.items()}

    a, p = _frame(data, "allocation", preds["allocation"], datasets, row_filter)
    cut = ((a["granted_share"] < 1) | (a["proportional_share"] < 1)).to_numpy()
    units, base = p["pred"] * a["plan"], a["proportional_share"] * a["plan"]
    out["allocation"] = {"rows": len(a), "mae_units": mae(units, a["allocated"]),
                         "baseline_proportional_mae_units": mae(base, a["allocated"]),
                         "rationed_rows": int(cut.sum()),
                         "rationed_mae_units": mae(units[cut], a["allocated"][cut]),
                         "rationed_baseline_mae_units": mae(base[cut], a["allocated"][cut])}

    pr, p = _frame(data, "production", preds["production"], datasets, row_filter)
    t = train["production"]
    mean_r = float((t["throughput"] * t["allocated"]).sum() / t["allocated"].sum())
    out["production"] = {"rows": len(pr), "mae_units": mae(p["pred"] * pr["allocated"], pr["started"]),
                         "baseline_mean_ratio_mae_units": mae(mean_r * pr["allocated"], pr["started"])}

    y, p = _frame(data, "yield", preds["yield"], datasets, row_filter)
    per_sku = train["yield"].groupby("sku")["yield"].mean()
    out["yield"] = {"rows": len(y), "mae_units": mae(p["pred"] * y["started"], y["good"]),
                    "baseline_sku_mean_mae_units": mae(y["sku"].map(per_sku) * y["started"], y["good"])}

    lt, p = _frame(data, "lead_time", preds["lead_time"], datasets, row_filter)
    out["lead_time"] = _lead_time(lt, p["probs"], p["fill"], train["lead_time"])
    return out


def _lead_time(lt: pd.DataFrame, probs: np.ndarray, fill: np.ndarray, train: pd.DataFrame) -> dict:
    values = np.array(DELAY_CLASSES, float)
    actual_delay = lt["delay"].to_numpy(float)
    actual = lt["quote"].to_numpy(float) + actual_delay
    mode = values[probs.argmax(-1)]
    pred_lt = np.maximum(1, np.rint(lt["quote"].to_numpy(float) + mode))
    late = (actual_delay > 0).astype(float)
    p_late = probs[:, DELAY_CLASSES.index(1):].sum(-1)
    train_rate = float((train["delay"] > 0).mean())
    cls = np.clip(np.rint(actual_delay), DELAY_CLASSES[0], DELAY_CLASSES[-1]).astype(int) - DELAY_CLASSES[0]
    freq = np.bincount(np.clip(np.rint(train["delay"]), DELAY_CLASSES[0], DELAY_CLASSES[-1]).astype(int)
                       - DELAY_CLASSES[0], minlength=len(DELAY_CLASSES)) + 0.5
    prior = freq / freq.sum()
    eps = 1e-9
    return {
        "orders": len(lt), "late_share_actual": float(late.mean()) if len(lt) else float("nan"),
        "mae_weeks": mae(pred_lt, actual), "exact_week_share": float(np.mean(pred_lt == actual)),
        "baseline_quote_mae_weeks": mae(lt["quote"], actual),
        "baseline_quote_exact_share": float(np.mean(lt["quote"] == actual)),
        "p_late_mean": float(p_late.mean()),
        "p_late_auc": float(roc_auc_score(late, p_late)) if 0 < late.sum() < len(late) else float("nan"),
        "p_late_brier": float(np.mean((p_late - late) ** 2)),
        "baseline_train_rate_brier": float(np.mean((train_rate - late) ** 2)),
        "log_loss": float(-np.mean(np.log(probs[np.arange(len(cls)), cls] + eps))),
        "baseline_prior_log_loss": float(-np.mean(np.log(prior[cls]))),
        "fill_mae_units": mae(fill * lt["qty_ordered"], lt["fill"] * lt["qty_ordered"]),
        "fill_baseline_full_mae_units": mae(lt["qty_ordered"], lt["fill"] * lt["qty_ordered"]),
    }


def average_predictions(members: list[dict]) -> dict:
    """Ensemble mean of several `predict` outputs (same rows)."""
    out = {}
    for name in members[0]:
        out[name] = {"rows": members[0][name]["rows"]}
        for key in members[0][name]:
            if key != "rows":
                out[name][key] = np.mean([m[name][key] for m in members], axis=0)
    return out


def ensemble_spread(members: list[dict], data: TrainingData) -> dict:
    """Average disagreement between members: allocation in units, P(late) in probability points."""
    a = data.rows["allocation"].frame.iloc[members[0]["allocation"]["rows"]]
    units = np.stack([m["allocation"]["pred"] for m in members]) * a["plan"].to_numpy()
    pl = np.stack([m["lead_time"]["probs"][:, DELAY_CLASSES.index(1):].sum(-1) for m in members])
    return {"members": len(members), "allocation_std_units_mean": float(units.std(0).mean()),
            "allocation_std_units_p95": float(np.percentile(units.std(0), 95)),
            "p_late_std_mean": float(pl.std(0).mean())}
