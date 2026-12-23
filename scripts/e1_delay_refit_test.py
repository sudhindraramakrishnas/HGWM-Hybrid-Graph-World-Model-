"""Do the simulated 13 weeks improve with the retrained supplier-delay operator?

    python scripts/e1_delay_refit_test.py --datasets seed_3     # one dataset (run several in parallel)
    python scripts/e1_delay_refit_test.py --collect             # tables over all finished datasets

Replays the logged decisions from the E1 start weeks with the old and the retrained copies of both
models: same starts, decisions and random numbers (separate per copy, 4 paths per copy).
Besides section 13.2's weekly errors: `receipts_total` = deliveries summed from week 1 to week h, so
a late delivery stops being an error once it arrives. `mean_ratio` = mean of the paths / truth.
Writes artifacts/delay_refit/rollout_<dataset>.parquet, rollout_errors.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e1_closed_loop_check import HORIZONS, replay_records  # noqa: E402
from e2_rank_policies import DEFAULT_CONFIG, ModelSet, start_weeks  # noqa: E402
from refit_delay import OUT, SUFFIX  # noqa: E402

from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.closed_loop_check import QUANTITIES, error_table, item_sets  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402

MODELS = ("hgwm", "features_only")
SETS = {**QUANTITIES, "receipts_total": "supplied"}


def with_total(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["path", "sku", "h"])
    return d.assign(receipts_total=d.groupby(["path", "sku"])["receipts"].cumsum())


def summary(rec: pd.DataFrame, truth: pd.DataFrame, sets) -> pd.DataFrame:
    keys = ["h", "sku", "quantity"]
    g = with_total(rec).melt(["path", "h", "sku"], list(SETS), "quantity").groupby(keys)["value"]
    q = g.quantile([0.1, 0.5, 0.9]).unstack().rename(columns={0.1: "p10", 0.5: "p50", 0.9: "p90"})
    t = with_total(truth.assign(path=0)).melt(["h", "sku"], list(SETS), "quantity", "truth")
    m = q.assign(mean=g.mean()).reset_index().merge(t, on=keys, validate="one_to_one")
    return m[[s in sets[SETS[k]] for s, k in zip(m["sku"], m["quantity"])]]


def run(name: str, cfg: dict) -> None:
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
    const_y, H, parts = world.constant_yield(cfg["train_last_week"]), cfg["horizon_weeks"], []
    sets = {}
    for m in MODELS:
        spec = cfg["models"][m]
        for version, folder in (("old", spec["dir"]), ("new", spec["dir"] + SUFFIX)):
            sets[m, version] = ModelSet(m, {**spec, "dir": folder}, world, schema, const_y, cfg["copies"])
    for t0 in start_weeks(cfg, cfg["datasets"])[name]:
        weeks = range(t0 + 1, t0 + H + 1)
        exo, start = {w: world.exogenous(w) for w in weeks}, world.state_at(t0, known_only=True)
        truth = history_frame(world, weeks).assign(h=lambda d, t0=t0: d["week"] - t0)
        for (m, version), ms in sets.items():
            rec = replay_records(start, ms, cfg["paths_per_copy"], world, exo, H, name, separate_draws=True)
            parts.append(summary(rec, truth, item_sets(world.net)).assign(run=version, model=m, dataset=name, start=t0))
        print(f"  {name} start {t0} done", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(OUT / f"rollout_{name}.parquet", index=False)


def collect(cfg: dict) -> None:
    rows = pd.concat([pd.read_parquet(OUT / f"rollout_{n}.parquet") for n in cfg["datasets"]], ignore_index=True)
    err = error_table(rows, HORIZONS)
    g = rows[rows["h"].isin(HORIZONS)].groupby(["run", "model", "quantity", "h"])
    err = err.merge((g["mean"].sum() / g["truth"].sum()).rename("mean_ratio").reset_index())
    err.to_csv(OUT / "rollout_errors.csv", index=False)
    for v in ("error_pct", "mean_ratio", "coverage"):
        print(f"\n{v}\n" + err.pivot_table(index=["quantity", "h"], columns=["model", "run"], values=v)
              .round(1 if v == "error_pct" else 2).to_string())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
    torch.set_num_threads(1)                 # several datasets run side by side
    for name in args.datasets:
        run(name, cfg)
    if args.collect:
        collect(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
