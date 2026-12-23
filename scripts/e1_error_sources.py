"""Where HGWM's rollout error comes from: its predictions are replaced by the truth, one step at a time.

    python scripts/e1_error_sources.py --datasets seed_3 seed_4          # one part
    python scripts/e1_error_sources.py --report                          # combine the parts

The logged decisions are replayed from the E1 start weeks (5 copies x 4 paths, separate draws). Steps
are cumulative; the drop from one to the next is what that source contributes, in this order:
  0 predicted       everything predicted, open orders' arrivals unknown (the E1 setting)
  1 open orders     + true arrivals of the orders open at the start
  2 new orders      + true lead time and fill of the orders placed during the rollout
  3 yield           + true yield and make lead times
  4 production      + true units started (allocation and production operators): must be 0 (exact replay)
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e1_closed_loop_check import HORIZONS, replay_records  # noqa: E402
from e2_rank_policies import DEFAULT_CONFIG, ModelSet, start_weeks  # noqa: E402

from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.closed_loop_check import compare, error_table, item_sets, path_summary  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402
from hgwm.transition.week_operators import OracleOperators  # noqa: E402

PATHS = 4
STEPS = ("0 predicted", "1 open orders", "2 new orders", "3 yield", "4 production")
TRUE_FIELDS = {"2 new orders": ("order_lead", "fill"), "3 yield": ("yield_frac", "yield_feature", "wip_lead"),
               "4 production": ("started", "whole_units")}


class PartlyTrue:
    """`model`'s outcomes with the chosen fields taken from the record."""

    def __init__(self, model, oracle, names: tuple[str, ...]):
        self.model, self.oracle, self.names = model, oracle, names

    def __call__(self, state, actions, exo, available):
        out = self.model(state, actions, exo, available)
        if not self.names:
            return out
        true = self.oracle(state, actions, exo, available)
        new = {}
        for n in self.names:
            v = getattr(true, n)
            new[n] = v.expand_as(getattr(out, n)) if isinstance(v, torch.Tensor) else v
        return replace(out, **new)


def run(names, cfg) -> pd.DataFrame:
    H = cfg["horizon_weeks"]
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    parts = []
    for name in names:
        t = time.perf_counter()
        world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
        ms = ModelSet("hgwm", cfg["models"]["hgwm"], world, schema, world.constant_yield(cfg["train_last_week"]),
                      cfg["copies"])
        make, prepare, oracle = ms.make, ms.prepare, OracleOperators(world.replay, world.tensors)
        for t0 in start_weeks(cfg, cfg["datasets"])[name]:
            weeks = range(t0 + 1, t0 + H + 1)
            exo = {w: world.exogenous(w) for w in weeks}
            truth = history_frame(world, weeks).assign(h=lambda d, t0=t0: d["week"] - t0)
            fields: tuple[str, ...] = ()
            for step in STEPS:
                fields += TRUE_FIELDS.get(step, ())
                known = step == STEPS[0]
                ms.prepare = prepare if known else None
                ms.make = lambda m, gen, f=fields: PartlyTrue(make(m, gen), oracle, f)
                rec = replay_records(world.state_at(t0, known_only=known), ms, PATHS, world, exo, H, name,
                                     separate_draws=True)
                parts.append(compare(path_summary(rec), truth, item_sets(world.net))
                             .assign(run=step, model="hgwm", dataset=name, start=t0))
        print(f"  {name}: {time.perf_counter() - t:.0f}s", flush=True)
    return pd.concat(parts, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e1_error_sources"))
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.report:
        names = args.datasets or cfg["datasets"]
        for name in names:
            run([name], cfg).to_parquet(out / f"rows_{name}.parquet", index=False)
        return 0
    missing = [d for d in cfg["datasets"] if not (out / f"rows_{d}.parquet").exists()]
    if missing:
        print(f"ERROR: run these datasets first: {missing}", file=sys.stderr)
        return 1
    rows = pd.concat([pd.read_parquet(out / f"rows_{d}.parquet") for d in cfg["datasets"]], ignore_index=True)
    err = error_table(rows, HORIZONS)
    err.to_csv(out / "error_sources.csv", index=False)
    print(err.pivot_table(index=["quantity", "h"], columns="run", values="error_pct").round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
