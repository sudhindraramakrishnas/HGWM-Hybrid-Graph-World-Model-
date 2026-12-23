"""E2 scores: does a model rank the policies as the generator does, and what does a wrong rank cost?

  policy_table      J per (dataset, start, condition, model, policy): model mean / P10 / P90 over
                    paths next to the generator's J
  per_start_scores  per (dataset, start, condition, model): Kendall tau of the model's order
                    against the generator's, value error (mean |J_model - J_gen| / J_gen) and
                    regret (generator J of the model's pick vs the best, as a share of the best)
  summary           means with bootstrap 90% intervals over start weeks, and the pooled tau
                    (J averaged over start weeks first)
  rank_errors       |model rank - generator rank| per policy and start (for the distance plot)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

RUN = ["dataset", "start", "condition"]
GEN = "generator"


def rescale_backlog(costs: pd.DataFrame, rate: float, base_rate: float) -> pd.DataFrame:
    """J with another backlog rate (the backlog part is linear in the rate)."""
    new = costs["backlog"] * rate / base_rate
    return costs.assign(J=costs["J"] - costs["backlog"] + new, backlog=new)


def policy_table(costs: pd.DataFrame) -> pd.DataFrame:
    g = costs.groupby(RUN + ["model", "policy"])["J"]
    tab = pd.concat({"J": g.mean(), "J_p10": g.quantile(0.1), "J_p90": g.quantile(0.9)}, axis=1).reset_index()
    truth = tab[tab["model"] == GEN][RUN + ["policy", "J"]].rename(columns={"J": "J_gen"})
    return tab[tab["model"] != GEN].merge(truth, on=RUN + ["policy"], how="inner")


def per_start_scores(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in table.groupby(RUN + ["model"]):
        if len(g) < 2:
            continue
        tau = kendalltau(g["J"], g["J_gen"]).statistic
        best = g["J_gen"].min()
        pick = g.loc[g["J"].idxmin(), "J_gen"]
        rows.append({**dict(zip(RUN + ["model"], key)), "n_policies": len(g), "tau": float(tau),
                     "value_error": float(((g["J"] - g["J_gen"]).abs() / g["J_gen"]).mean()),
                     "regret": float((pick - best) / best),
                     "inside_band": float(((g["J_gen"] >= g["J_p10"]) & (g["J_gen"] <= g["J_p90"])).mean())})
    return pd.DataFrame(rows)


def bootstrap_mean(values: np.ndarray, n: int = 2000, seed: int = 0, level: float = 0.9) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, values.size), replace=True).mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def pooled_tau(table: pd.DataFrame, n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Tau over policies after averaging J over start weeks; interval by resampling start weeks."""
    rows = []
    rng = np.random.default_rng(seed)
    for (cond, model), g in table.groupby(["condition", "model"]):
        runs = g[["dataset", "start"]].drop_duplicates().to_numpy()
        piv_m = g.pivot_table(index=["dataset", "start"], columns="policy", values="J")
        piv_g = g.pivot_table(index=["dataset", "start"], columns="policy", values="J_gen")
        tau = kendalltau(piv_m.mean(0), piv_g.mean(0)).statistic
        boots = []
        for _ in range(n):
            idx = rng.integers(0, len(runs), len(runs))
            boots.append(kendalltau(piv_m.iloc[idx].mean(0), piv_g.iloc[idx].mean(0)).statistic)
        lo, hi = np.nanquantile(boots, [0.05, 0.95])
        rows.append({"condition": cond, "model": model, "pooled_tau": float(tau), "pooled_tau_lo": float(lo),
                     "pooled_tau_hi": float(hi), "n_runs": len(runs)})
    return pd.DataFrame(rows)


def summary(scores: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, model), g in scores.groupby(["condition", "model"]):
        row = {"condition": cond, "model": model, "n_runs": len(g)}
        for c in ("tau", "value_error", "regret", "inside_band"):
            lo, hi = bootstrap_mean(g[c].to_numpy())
            row.update({c: float(g[c].mean()), f"{c}_lo": lo, f"{c}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows).merge(pooled_tau(table), on=["condition", "model"], how="left",
                                    suffixes=("", "_pooled"))


def rank_errors(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    grp = t.groupby(RUN + ["model"])
    t["rank_model"] = grp["J"].rank(method="average")
    t["rank_gen"] = grp["J_gen"].rank(method="average")
    t["rank_error"] = (t["rank_model"] - t["rank_gen"]).abs()
    t["value_error"] = (t["J"] - t["J_gen"]).abs() / t["J_gen"]
    return t
