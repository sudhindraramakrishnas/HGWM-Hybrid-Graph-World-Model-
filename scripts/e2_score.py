"""E2: score the policy runs of scripts/e2_rank_policies.py.

    python scripts/e2_score.py [--runs artifacts/e2_ranking]

Reads costs.csv and generator_records.parquet from --runs; writes there:
  policy_table.csv            J per run, policy and model next to the generator's J (+ distance)
  scores_per_start.csv        tau, value error, regret, band coverage per start week and model
  summary.csv                 means with bootstrap 90% intervals + pooled tau, per condition and model;
                              repeated for the backlog-rate checks (column backlog_rate)
  rank_error_vs_distance.csv  binned rank error and value error by distance from past practice
  rank_error_vs_distance.png  the plot (from the CSV above)
  logged_decisions.parquet    the reference: logged order decisions of the training datasets (cached)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.datagen.policy_run import base_run, seed_context  # noqa: E402
from hgwm.policy.distance import PracticeReference, run_distances  # noqa: E402
from hgwm.policy.scoring import (per_start_scores, policy_table, rank_errors, rescale_backlog,  # noqa: E402
                                 summary)

TRAINING_SEEDS = (0, 1, 2)
DISTANCE_BINS = 6


def logged_decisions(cfg: dict, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    gen_cfg = load_generator_config(ROOT / cfg["generator_config"])
    calib = load_calibration(ROOT / cfg["calibration"], gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)
    rows = []
    for seed in TRAINING_SEEDS:
        decisions: list = []
        base_run(seed_context(gen_cfg, calib, seed), [], decisions=decisions)
        rows += [{"seed": seed, **d} for d in decisions]
        print(f"  logged decisions of seed {seed}: {len(decisions)} rows", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    return df


def binned(errors: pd.DataFrame) -> pd.DataFrame:
    e = errors.dropna(subset=["distance"])
    edges = np.unique(np.quantile(e["distance"], np.linspace(0, 1, DISTANCE_BINS + 1)))
    e = e.assign(bin=pd.cut(e["distance"], edges, include_lowest=True))
    g = e.groupby(["condition", "model", "bin"], observed=True)
    out = g.agg(distance=("distance", "mean"), rank_error=("rank_error", "mean"),
                value_error=("value_error", "mean"), n=("rank_error", "size")).reset_index()
    return out.assign(bin=out["bin"].astype(str))


def plot(b: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(b["condition"].unique())
    fig, axes = plt.subplots(1, len(conds), figsize=(5.5 * len(conds), 4), squeeze=False, sharey=True)
    for ax, cond in zip(axes[0], conds):
        for model, g in b[b["condition"] == cond].groupby("model"):
            ax.plot(g["distance"], g["rank_error"], marker="o", label=model)
        ax.set_title(cond)
        ax.set_xlabel("distance from past practice (mean nearest-neighbour, standardised)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("mean |rank error| (positions)")
    axes[0][-1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "artifacts" / "e2_ranking"))
    ap.add_argument("--config", default=str(ROOT / "config" / "policy_eval.yaml"))
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    costs_path, rec_path = runs / "costs.csv", runs / "generator_records.parquet"
    if not costs_path.exists() or not rec_path.exists():
        print(f"ERROR: run scripts/e2_rank_policies.py first ({costs_path} missing)", file=sys.stderr)
        return 1
    costs = pd.read_csv(costs_path)
    ref = PracticeReference.fit(logged_decisions(cfg, runs / "logged_decisions.parquet"))
    dist = run_distances(pd.read_parquet(rec_path), ref)

    base_rate = cfg["cost"]["backlog_rate_per_week"]
    summaries = []
    for rate in [base_rate] + list(cfg["cost"].get("backlog_rate_checks", [])):
        c = costs if rate == base_rate else rescale_backlog(costs, rate, base_rate)
        table = policy_table(c).merge(dist, on=["dataset", "start", "condition", "policy"], how="left")
        scores = per_start_scores(table)
        summaries.append(summary(scores, table).assign(backlog_rate=rate))
        if rate == base_rate:
            table.to_csv(runs / "policy_table.csv", index=False)
            scores.to_csv(runs / "scores_per_start.csv", index=False)
            b = binned(rank_errors(table))
            b.to_csv(runs / "rank_error_vs_distance.csv", index=False)
            plot(b, runs / "rank_error_vs_distance.png")
    out = pd.concat(summaries, ignore_index=True)
    out.to_csv(runs / "summary.csv", index=False)
    cols = ["backlog_rate", "condition", "model", "n_runs", "tau", "tau_lo", "tau_hi", "pooled_tau",
            "value_error", "regret", "inside_band"]
    print(out[cols].round(3).to_string(index=False))
    print(f"\nWrote {runs / 'summary.csv'} and the tables / plot next to it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
