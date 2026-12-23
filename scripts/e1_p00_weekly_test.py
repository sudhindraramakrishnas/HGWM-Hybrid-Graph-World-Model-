"""E1, the P00 test: every week, P00 gets the logged state; its decisions should match the log.

    python scripts/e1_p00_weekly_test.py                                    # datasets 3-7, weeks 32-221
    python scripts/e1_p00_weekly_test.py --datasets seed_3 --weeks 100 120

The planner is the one that runs inside HGWM (hgwm.policy.planner). No learned model is used and the
state is reset to the truth every week, so mismatches do not build up. Compared with the log:
  production plan            the frozen plans set at the end of the week
  safety stock boost         the week each boost runs to
  expedite                   weekly expedites, P00 given the true arrival dates (as the generator is)
  expedite (promised dates)  the same, P00 given only the dates suppliers promised (as in a rollout)
  order                      units ordered; P00 orders before production on planned use, the log after it
  order (actual use known)   the same rule given the real use: shows whether timing is the only cause
Monthly S&OP expedites are only counted: P00 replays them one week later by design.

Writes p00_summary.csv, p00_by_dataset.csv, p00_mismatches.csv (every mismatch with its cause).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.datagen.policy_run import base_run, seed_context  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.decision_check import check_week, summary  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience  # noqa: E402

FIRST_WEEK, LAST_WEEK = 32, 221          # test weeks 222-260 stay untouched


def logged_decisions(world: HistoryWorld) -> tuple[dict, dict, pd.DataFrame]:
    """week -> {sku: units ordered}, week -> {po_id: 1} (planner expedites), and the S&OP expedites."""
    po, ex = world.ds.table("tx_purchase_orders"), world.ds.table("tx_expedites")
    orders = {int(w): {r.sku: int(r.qty_ordered) for r in g.itertuples()} for w, g in po.groupby("week_placed")}
    mine = ex[ex["source"] == "planner"]
    return (orders, {int(w): {r.po_id: 1 for r in g.itertuples()} for w, g in mine.groupby("week")},
            ex[ex["source"] == "sop"])


def run_dataset(name: str, weeks: range, cfg, gen_cfg, calib, schema, patience) -> tuple[pd.DataFrame, int]:
    ctx = seed_context(gen_cfg, calib, int(name.split("_")[1]))
    base = base_run(ctx, range(weeks[0] - 1, weeks[-1] + 1), last_week=weeks[-1])
    world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
    orders, expedites, sop = logged_decisions(world)
    rows = [r for t in weeks for r in check_week(ctx, base, world, orders.get(t, {}), expedites.get(t, {}), t)]
    return pd.DataFrame(rows).assign(dataset=name), int(sop["week"].isin(weeks).sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "policy_eval.yaml"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--weeks", nargs=2, type=int, default=[FIRST_WEEK, LAST_WEEK], metavar=("FIRST", "LAST"))
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e1_p00_test"))
    args = ap.parse_args(argv)
    if not FIRST_WEEK <= args.weeks[0] <= args.weeks[1] <= LAST_WEEK:
        print(f"ERROR: weeks must be in {FIRST_WEEK}..{LAST_WEEK} (test weeks untouched)", file=sys.stderr)
        return 1
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    datasets = args.datasets or cfg["datasets"]
    if set(datasets) - set(cfg["datasets"]):
        print(f"ERROR: datasets must be among {cfg['datasets']}", file=sys.stderr)
        return 1
    gen_cfg = load_generator_config(ROOT / cfg["generator_config"])
    calib = load_calibration(ROOT / cfg["calibration"], gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    weeks, parts, sop = range(args.weeks[0], args.weeks[1] + 1), [], 0
    for name in datasets:
        t = time.perf_counter()
        rows, n = run_dataset(name, weeks, cfg, gen_cfg, calib, schema, patience)
        parts.append(rows)
        sop += n
        print(f"  {name}: {time.perf_counter() - t:.0f}s", flush=True)
    df = pd.concat(parts, ignore_index=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = summary(df)
    total.to_csv(out / "p00_summary.csv")
    pd.concat({d: summary(g) for d, g in df.groupby("dataset")}, names=["dataset"]).to_csv(out / "p00_by_dataset.csv")
    bad = df[~df["match"]]
    bad[["dataset", "week", "decision", "item", "logged", "p00", "cause"]].to_csv(out / "p00_mismatches.csv", index=False)
    print(f"\nP00 against the log, {len(datasets)} datasets x weeks {weeks[0]}-{weeks[-1]}\n" + total.to_string())
    print("\nCauses\n" + bad.groupby(["decision", "cause"]).size().to_string())
    print(f"\nS&OP expedites in the log (replayed a week later by design): {sop}\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
