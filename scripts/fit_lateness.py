"""Fit the lateness the heads leave out (hgwm.operators.lateness) on the training datasets 0-2.

    python scripts/fit_lateness.py

Late in-house lots: logistic regression on how busy the line is; threshold and decay picked on the
validation weeks (183-221), coefficients fitted on weeks 2-182, one bootstrap of 13-week blocks per
copy. Linked supplier delays: pairwise likelihood of two orders of one supplier both being late,
given the delay head's odds, weeks 2-221. Late shift: log-odds shift that matches the share late.
Writes lateness.json next to the copies of HGWM and features-only, and artifacts/lateness/fit.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e2_rank_policies import DEFAULT_CONFIG  # noqa: E402

from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.operators.lateness import LATENESS_FILE, Lateness, LotLateness, SupplierPatches  # noqa: E402
from hgwm.transition.lateness_start import line_loads, line_memory  # noqa: E402
from hgwm.transition.open_order_odds import PROB_COLUMNS, load_odds  # noqa: E402

DATASETS, FIRST, TRAIN_LAST, LAST = ("seed_0", "seed_1", "seed_2"), 2, 182, 221
THRESHOLDS, DECAYS = np.round(np.arange(0.80, 0.95, 0.01), 2), (0.7, 0.8, 0.85, 0.9)
COPIES, BLOCK, MAX_LAG = 5, 13, 13


def lot_rows(ds, name: str, threshold: float, decay: float) -> pd.DataFrame:
    po = ds.table("tx_production_orders")
    lines = sorted(ds.table("tx_capacity")["line"].unique())
    weeks, load = line_loads(ds, lines)
    busy = (load >= threshold).astype(float)
    memory = line_memory(LotLateness(threshold, decay, ((0.0, 0.0, 0.0),)), busy)
    lots = po[po["start_week"].between(FIRST, LAST)]
    t, r = lots["start_week"].to_numpy() - weeks[0], lots["line"].map({x: i for i, x in enumerate(lines)}).to_numpy()
    return pd.DataFrame({"dataset": name, "week": lots["start_week"].to_numpy(), "busy": busy[t, r],
                         "memory": memory[t, r],
                         "extra": (lots["actual_completion_week"] - lots["planned_completion_week"]).to_numpy()})


def fit_lots(data: dict) -> tuple[LotLateness, dict]:
    best = None
    for th in THRESHOLDS:
        for dc in DECAYS:
            d = pd.concat([lot_rows(ds, n, th, dc) for n, ds in data.items()])
            tr, va = d[d["week"] <= TRAIN_LAST], d[d["week"] > TRAIN_LAST]
            m = LogisticRegression(C=100).fit(tr[["busy", "memory"]].to_numpy(), tr["extra"] > 0)
            q = m.predict_proba(va[["busy", "memory"]].to_numpy())[:, 1]
            score = log_loss(va["extra"] > 0, q)
            if best is None or score < best[0]:
                best = (score, float(th), dc, d, q)
    score, th, dc, d, q = best
    tr, va = d[d["week"] <= TRAIN_LAST], d[d["week"] > TRAIN_LAST]
    late = d.loc[d["extra"] > 0, "extra"]
    if d["extra"].min() < 0 or late.max() != 1:
        raise ValueError("lots finish early or more than one week late: the model assumes 0 or 1 week")
    blocks = [g for _, g in tr.groupby(["dataset", tr["week"] // BLOCK])]
    coef = []
    for c in range(COPIES):
        rng = np.random.default_rng(c)
        b = pd.concat([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        m = LogisticRegression(C=100).fit(b[["busy", "memory"]].to_numpy(), b["extra"] > 0)
        coef.append((float(m.intercept_[0]), float(m.coef_[0, 0]), float(m.coef_[0, 1])))
    y = va["extra"] > 0
    notes = {"lots_val": len(va), "late_val": float(y.mean()), "predicted_val": float(q.mean()),
             "log_loss_val": float(score), "log_loss_val_constant": float(log_loss(y, np.full(len(y), (tr["extra"] > 0).mean()))),
             "auc_val": float(roc_auc_score(y, q))}
    return LotLateness(th, dc, tuple(coef), 1), notes


def order_rows(data: dict, odds: pd.DataFrame) -> pd.DataFrame:
    odds = odds.assign(p=odds[list(PROB_COLUMNS[2:])].sum(axis=1)).groupby(["dataset", "sku", "week"])["p"].mean().reset_index()
    out = []
    for name, ds in data.items():
        po, gr = ds.table("tx_purchase_orders"), ds.table("tx_goods_receipts")[["po_id", "week_received"]]
        n_ex = ds.table("tx_expedites").groupby("po_id").size().rename("n_ex")
        d = po.merge(gr, on="po_id").merge(n_ex, left_on="po_id", right_index=True, how="left").fillna({"n_ex": 0})
        d = d[d["week_placed"].between(FIRST, LAST)]
        out.append(pd.DataFrame({"dataset": name, "sku": d["sku"], "supplier": d["supplier"], "week": d["week_placed"],
                                 "late": (d["week_received"] + d["n_ex"] > d["promised_week"]).astype(float)}))
    return pd.concat(out).merge(odds, on=["dataset", "sku", "week"], validate="one_to_one")


def fit_shift(o: pd.DataFrame) -> float:
    return float(brentq(lambda s: expit(logit(o["p"]) + s).mean() - o["late"].mean(), -3, 3))


def fit_patches(o: pd.DataFrame) -> tuple[SupplierPatches, dict]:
    pairs = []
    for _, g in o.groupby(["dataset", "supplier"]):
        w, p, y = g["week"].to_numpy(), g["p"].to_numpy(), g["late"].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        lag = np.abs(w[i] - w[j])
        k = lag <= MAX_LAG
        pairs.append(np.column_stack([lag[k], p[i][k], p[j][k], y[i][k], y[j][k]]))
    lag, p1, p2, y1, y2 = np.concatenate(pairs).T
    t1, t2 = norm.ppf(1 - p1), norm.ppf(1 - p2)
    x, wt = np.polynomial.hermite_e.hermegauss(30)
    wt = wt / wt.sum()

    def nll(theta) -> float:
        rho, phi = expit(theta[0]), expit(theta[1])
        r = np.clip(rho * phi ** lag, 0, 0.999)[:, None]
        a = norm.cdf((np.sqrt(r) * x - t1[:, None]) / np.sqrt(1 - r))
        b = norm.cdf((np.sqrt(r) * x - t2[:, None]) / np.sqrt(1 - r))
        like = np.where(y1[:, None] > 0, a, 1 - a) * np.where(y2[:, None] > 0, b, 1 - b)
        return -float(np.log(np.clip(like @ wt, 1e-12, None)).mean())
    best = min((minimize(nll, s, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-7}) for s in ([0, 1], [-1, 2])),
               key=lambda r: r.fun)
    rho, phi = float(expit(best.x[0])), float(expit(best.x[1]))
    return SupplierPatches(round(rho, 4), round(phi, 4)), {"pairs": len(lag), "nll": best.fun, "nll_independent": nll([-30, 0])}


def main() -> int:
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
    data = {n: load_dataset(ROOT / cfg["data_root"] / n) for n in DATASETS}
    lots, lot_notes = fit_lots(data)
    print("late lots:", lots, {k: round(v, 4) for k, v in lot_notes.items()})
    rows = []
    for name in ("hgwm", "features_only"):
        spec = cfg["models"][name]
        folder = ROOT / spec["dir"] / "mlp" / spec["variant"]
        o = order_rows(data, load_odds(folder))
        shift = fit_shift(o)
        patches, notes = fit_patches(o)
        notes = {**notes, "orders": len(o), "late": float(o["late"].mean()), "predicted_late": float(o["p"].mean()),
                 "late_shift_to_match": shift}
        Lateness(lots, patches, 0.0, {"lots": lot_notes, "suppliers": notes, "fitted_on": list(DATASETS)}).save(folder / LATENESS_FILE)
        print(name, patches, {k: round(v, 4) for k, v in notes.items()})
        rows.append({"model": name, "rho": patches.rho, "phi": patches.phi, **notes, **lot_notes})
    out = ROOT / "artifacts" / "lateness"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "fit.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
