"""Does sharing the random draws across copies explain the E1 replay errors?

    python scripts/e1_draws_test.py            # HGWM, all E1 start weeks, replay only (~15 min)

The logged decisions are replayed from the E1 start weeks with the same 5 copies and noise, with
the draws shared by all copies (as in E1/E2) or separate per copy, and with 4 or 20 paths per copy
(the 4 are the first 4 of the 20). Only the median path's error and the band coverage are compared.
Writes draws_test.csv (error per setting) and draws_test_by_start.csv (for a paired comparison).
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
sys.path.insert(0, str(ROOT / "scripts"))

from e1_closed_loop_check import HORIZONS, replay_records  # noqa: E402
from e2_rank_policies import DEFAULT_CONFIG, ModelSet, start_weeks  # noqa: E402

from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.closed_loop_check import compare, error_table, item_sets, path_summary  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402

FEW, MANY = 4, 20


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--starts-per-dataset", type=int, help="only the first n (smoke run)")
    ap.add_argument("--model", default="hgwm")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e1_draws_test"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    H, starts = cfg["horizon_weeks"], start_weeks(cfg, cfg["datasets"])
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    parts = []
    for name in args.datasets or cfg["datasets"]:
        t = time.perf_counter()
        world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
        ms = ModelSet(args.model, cfg["models"][args.model], world, schema,
                      world.constant_yield(cfg["train_last_week"]), cfg["copies"])
        for t0 in starts[name][:args.starts_per_dataset]:
            weeks = range(t0 + 1, t0 + H + 1)
            exo, start = {w: world.exogenous(w) for w in weeks}, world.state_at(t0, known_only=True)
            truth = history_frame(world, weeks).assign(h=lambda d, t0=t0: d["week"] - t0)
            for draws in ("shared", "separate"):
                rec = replay_records(start, ms, MANY, world, exo, H, name, separate_draws=draws == "separate")
                for n in (FEW, MANY):
                    part = compare(path_summary(rec[rec["path"] % MANY < n]), truth, item_sets(world.net))
                    parts.append(part.assign(run=f"{draws}, {n} paths", model=args.model, dataset=name, start=t0))
        print(f"  {name}: {time.perf_counter() - t:.0f}s", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    err = error_table(rows, HORIZONS)
    err.to_csv(out / "draws_test.csv", index=False)
    pd.concat([error_table(g, HORIZONS).assign(dataset=d, start=s) for (d, s), g in rows.groupby(["dataset", "start"])],
              ignore_index=True).to_csv(out / "draws_test_by_start.csv", index=False)
    for value in ("error_pct", "coverage"):
        print(f"\n{value}\n" + err.pivot_table(index=["quantity", "h"], columns="run", values=value)
              .round(2 if value == "coverage" else 1).to_string())
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
