"""Do the learned supplier IDs encode each supplier's long-run delay rate?

    python scripts/node_id_probe.py

Training datasets only (seed_0..2, orders placed in weeks 2-182); the scoring datasets are not read.
Late = received after the promised week. For each of the 5 frozen HGWM copies, three checks on the
12 supplier ID vectors (16 numbers each):
  1. agreement: do the suppliers' late rates repeat across the three training datasets?
  2. leave-one-out ridge: predict a supplier's late rate from its ID, fitted on the other 11
     (Spearman rho between prediction and truth);
  3. similarity: are suppliers with similar late rates closer in ID space (Mantel test)?
Check 2 is also run against each dataset's own late rates (no shuffles).
Checks 2-3 are compared with N_PERM random shuffles of the late rates (p = share of shuffles at
least as good). Writes artifacts/node_id_probe/{late_rates.csv, probe.csv}.
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.graph.build_graph import build_static_graph  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402

COPIES = ROOT / "artifacts" / "outlook_6g_pretrain_late_only" / "mlp" / "snapshot_full"
TRAIN_SEEDS, WEEKS = (0, 1, 2), (2, 182)
OUT = ROOT / "artifacts" / "node_id_probe"
N_PERM, ALPHA, RNG_SEED = 2000, 1.0, 0
SUBTIER_FED, NEVER_DISRUPTED = {"S1", "S3", "S4", "S7", "S12"}, {"S8", "S10"}   # config/data_gen_large.yaml


def late_rates(seed: int) -> pd.Series:
    d = ROOT / "data_large" / f"seed_{seed}"
    po = pd.read_csv(d / "tx_purchase_orders.csv")
    gr = pd.read_csv(d / "tx_goods_receipts.csv").drop_duplicates("po_id")
    df = po[["po_id", "week_placed"]].merge(gr[["po_id", "supplier", "promised_week", "actual_week"]], on="po_id")
    df = df[df.week_placed.between(*WEEKS)]
    return (df.actual_week > df.promised_week).groupby(df.supplier).mean().rename(f"seed_{seed}")


def supplier_order() -> list[str]:
    ds = load_dataset(ROOT / "data_large" / "seed_0")
    ids = build_static_graph(ds, load_schema(ROOT / "config" / "network.yaml")).node_ids["sup"]
    return [i.split("_", 1)[-1] for i in ids]


def loo_ridge(E: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.empty_like(y)
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        X, t = E[k] - E[k].mean(0), y[k] - y[k].mean()
        w = np.linalg.solve(X.T @ X + ALPHA * np.eye(X.shape[1]), X.T @ t)
        pred[i] = y[k].mean() + (E[i] - E[k].mean(0)) @ w
    return pred


def mantel(D: np.ndarray, y: np.ndarray) -> float:
    iu = np.triu_indices(len(y), 1)
    return float(np.corrcoef(D[iu], np.abs(y[:, None] - y[None, :])[iu])[0, 1])


def probe(E: np.ndarray, y: np.ndarray, rng) -> dict:
    D = np.linalg.norm(E[:, None] - E[None, :], axis=-1)
    rho, man = spearmanr(loo_ridge(E, y), y)[0], mantel(D, y)
    perm_rho, perm_man = [], []
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        perm_rho.append(spearmanr(loo_ridge(E, yp), yp)[0])
        perm_man.append(mantel(D, yp))
    return {"loo_spearman": rho, "loo_p": float(np.mean(np.array(perm_rho) >= rho)),
            "mantel_r": man, "mantel_p": float(np.mean(np.array(perm_man) >= man))}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    order = supplier_order()
    rates = pd.concat([late_rates(s) for s in TRAIN_SEEDS], axis=1).reindex(order)
    rates["mean"] = rates.mean(axis=1)
    rates["group"] = ["sub-supplier fed" if s in SUBTIER_FED else "never disrupted" if s in NEVER_DISRUPTED
                      else "other" for s in rates.index]
    rates.to_csv(OUT / "late_rates.csv", index_label="supplier")
    agree = [spearmanr(rates[a], rates[b])[0] for a, b in combinations([f"seed_{s}" for s in TRAIN_SEEDS], 2)]
    y = rates["mean"].to_numpy()
    rng, rows = np.random.default_rng(RNG_SEED), []
    for k in range(5):
        m, _ = load_operator_model(COPIES / f"member_{k}")
        E = m.memory.identity["sup"].detach().numpy()
        per_seed = {f"loo_spearman_seed_{s}": spearmanr(loo_ridge(E, rates[f"seed_{s}"].to_numpy()),
                                                         rates[f"seed_{s}"])[0] for s in TRAIN_SEEDS}
        rows.append({"copy": k, "id_norm_mean": float(np.linalg.norm(E, axis=1).mean()), **probe(E, y, rng),
                     **per_seed})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "probe.csv", index=False)
    print(rates.round(3).to_string())
    print(f"\nAgreement of late rates across training datasets (Spearman, 3 pairs): {np.round(agree, 2)}")
    print(res.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
