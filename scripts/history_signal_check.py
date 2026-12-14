"""Phase 6G diagnostic: is there history signal in the data, independent of the encoder?

    python scripts/history_signal_check.py

Gradient boosting on the same outlook targets, rows and seeds as scripts/outlook_6g.py (train
seeds 0-2, train weeks; scored on seeds 3-7, weeks 2-221, 4-week windows inside the split):
  no-history  the node's identity, its current state (snapshot columns) and week k's conditions
  history     + the hist_* columns and the delivery record; supplier rows also get every
              supplier's late receipts in the last 4 weeks (so a common cause could show)
Measure: MSE of the point forecast (Brier for flags), relative to the trailing rule (1.0 = rule).
If `history` is not clearly below `no-history`, the data holds little history signal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import load_dataset

sys.path.insert(0, str(ROOT / "scripts"))
from fit_operators import artifact_dir

from hgwm.encoder.history_summary import compact_history
from hgwm.encoder.outlook_state import with_outlook_state
from hgwm.encoder.rich_state import with_rich_state
from hgwm.graph.schema import SUP, load_schema
from hgwm.graph.snapshots import load_graph_tensors
from hgwm.operators.conditions import build_conditions
from hgwm.operators.known import RECORD_FEATURES
from hgwm.operators.outlook import (
    OUTLOOK_TYPES,
    SPLIT_ENDS,
    build_outlook,
    columns,
    horizon_mask,
)

DATA = ROOT / "data_large"
TRAIN = ["seed_0", "seed_1", "seed_2"]
HELD = [f"seed_{k}" for k in range(3, 8)]
SIBLING_LAGS = 4


INPUTS = "compact" if "compact" in sys.argv[1:] else "raw"     # python scripts/history_signal_check.py compact


def load(name, schema):
    ds = load_dataset(DATA / name)
    if INPUTS == "compact":
        t = compact_history(load_graph_tensors(artifact_dir("graph", DATA, name)), ds, schema)
        keys = {nt: [i[len(schema.node_types[nt].id_prefix):] for i in t.node_ids[nt]] for nt in OUTLOOK_TYPES}
        return t, build_conditions(ds, t, schema), build_outlook(ds, t.weeks, keys)
    t = with_outlook_state(with_rich_state(load_graph_tensors(artifact_dir("graph", DATA, name)), ds, schema), ds, schema)
    keys = {nt: [i[len(schema.node_types[nt].id_prefix):] for i in t.node_ids[nt]] for nt in OUTLOOK_TYPES}
    return t, build_conditions(ds, t, schema), build_outlook(ds, t.weeks, keys)


def features(t, cond, nt: str, history: bool) -> tuple[np.ndarray, list[str]]:
    """[T, n, F] per node: identity, snapshot (+ history) columns, week-k conditions."""
    names = list(t.feature_names[nt])
    hist = [i for i, c in enumerate(names) if c.startswith(("hist_", "sum_")) or (nt == SUP and c in RECORD_FEATURES)]
    keep = [i for i in range(len(names)) if history or i not in hist]
    x = np.asarray(t.x[nt], dtype=np.float64)[..., keep]
    T, n = x.shape[:2]
    ident = np.broadcast_to(np.arange(n, dtype=float)[None, :, None], (T, n, 1))
    parts = [ident, x, cond.cond[nt]]
    if history and nt == SUP:                       # every supplier's recent late receipts, for every supplier row
        late = ([names.index(f"hist_late_l{j}") for j in range(1, SIBLING_LAGS + 1)] if "hist_late_l1" in names
                else [names.index(c) for c in ("late_4w", "on_time_4w", "sum_delay_4w")])
        allsup = np.asarray(t.x[nt], dtype=np.float64)[..., late].reshape(T, 1, -1)
        parts.append(np.broadcast_to(allsup, (T, n, allsup.shape[-1])))
    return np.concatenate(parts, axis=-1), []


def stack(data, names, nt, j, history, rows_fn):
    X, y, b = [], [], []
    for n in names:
        t, cond, oa = data[n]
        weeks = np.asarray(t.weeks)
        rows = rows_fn(weeks)
        f, _ = features(t, cond, nt, history)
        X.append(f[rows].reshape(-1, f.shape[-1]))
        y.append(oa.target[nt][rows][..., j].reshape(-1))
        b.append(oa.base[nt][rows][..., j].reshape(-1))
    X, y, b = np.concatenate(X), np.concatenate(y), np.concatenate(b)
    ok = np.isfinite(y)
    return X[ok], y[ok], b[ok]


def main() -> int:
    schema = load_schema(ROOT / "config" / "network.yaml")
    data = {n: load(n, schema) for n in TRAIN + HELD}
    train_rows = lambda w: horizon_mask(w) & (w + 1 <= SPLIT_ENDS[0])
    score_rows = lambda w: horizon_mask(w) & (w + 1 <= SPLIT_ENDS[1])
    report = {}
    print(f"{'column':13s} {'grp':3s} {'n':>6s} | {'rule':>5s} {'const':>6s} {'no-hist':>8s} {'history':>8s} | history gain")
    for nt in OUTLOOK_TYPES:
        for j, col in enumerate(columns(nt)):
            res = {}
            for history in (False, True):
                Xtr, ytr, btr = stack(data, TRAIN, nt, j, history, train_rows)
                Xte, yte, bte = stack(data, HELD, nt, j, history, score_rows)
                const = float(ytr.mean())
                if col.kind == "flag":
                    if len(np.unique(ytr)) < 2:
                        break
                    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                       min_samples_leaf=40, l2_regularization=1.0,
                                                       early_stopping=True, validation_fraction=0.2, random_state=0)
                    p = m.fit(Xtr, ytr.astype(int)).predict_proba(Xte)[:, 1]
                else:
                    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                      min_samples_leaf=40, l2_regularization=1.0,
                                                      early_stopping=True, validation_fraction=0.2, random_state=0)
                    p = m.fit(Xtr, ytr).predict(Xte)
                    if col.kind == "share":
                        p = np.clip(p, 0, 1)
                rule = np.where(np.isfinite(bte), bte, const)
                mse_rule = float(np.mean((rule - yte) ** 2))
                res["n"] = len(yte)
                res["rule"] = 1.0
                res["constant"] = float(np.mean((const - yte) ** 2)) / mse_rule
                res["history" if history else "no-history"] = float(np.mean((p - yte) ** 2)) / mse_rule
            if "history" not in res:
                continue
            gain = (res["no-history"] - res["history"]) / res["no-history"]
            res["history_gain"] = gain
            report[col.name] = {"group": col.group, **res}
            print(f"{col.name:13s} {col.group:3s} {res['n']:6d} | {1.0:5.2f} {res['constant']:6.3f} "
                  f"{res['no-history']:8.3f} {res['history']:8.3f} | {gain:+.1%}", flush=True)
    out = ROOT / "artifacts" / "outlook_6g" / f"history_signal_check{'_compact' if INPUTS == 'compact' else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
