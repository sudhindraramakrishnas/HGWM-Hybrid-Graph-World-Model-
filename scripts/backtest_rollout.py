"""Phase 6 back-test: roll the world model 1-8 weeks from actual states and score it on history.

    python scripts/backtest_rollout.py                         # all seeds, starts 183..213
    python scripts/backtest_rollout.py --seeds seed_0 --starts 183 190 --samples 5
    python scripts/backtest_rollout.py --models artifacts/operators_6e --held-out         --seeds seed_15 seed_16 seed_17 seed_18 seed_19 --out artifacts/rollout_6e   # Phase 6E

For every dataset and start week t (validation only; test weeks untouched), the actual
state at the close of t is rolled forward with the ACTUAL decisions and exogenous values
(decision D2) by three operator sets:
  encoder        5 trained members (compact-16) x S sampled delays
  features-only  5 members without the encoder x S samples
  rule           proportional allocation, full throughput, constant yield, quote, full fill
Each week's predicted stock, backlog, in transit, receipts, production started and
shipments are compared with what happened: error of the median path (the point estimate
that minimises absolute error; deliveries are lumpy, so the mean of paths smears them),
bias of the mean, and band coverage: how often the actual lies inside P10-P90.
The start state holds only what was known at week t (open orders expected on their
promised week), so no future delay of an already-placed order leaks in.
--held-out: the datasets were never used in training (Phase 6E), so any start week from
31 to 221 - horizon may be used; test weeks stay untouched either way.

Phase 6F.8 (world model):
    python scripts/backtest_rollout.py --data-root data_large --gen-config config/data_gen_large.yaml         --held-out --every 4 --seeds seed_3 seed_4 seed_5 seed_6 seed_7         --models artifacts/operators_6f_v31 --variants features-only --learned-yield         --world artifacts/outlook_6g_pretrain --world-variants snapshot_full --out artifacts/rollout_6f
  --world: folder with scaler_world.json, condition_scaler.json and mlp/<variant>/member_k (6F world
  models; inputs rebuilt each week by hgwm.transition.world_inputs); --learned-yield: the other
  variants use their yield head instead of the constant yield.

Writes artifacts/rollout/backtest_rows.parquet and backtest_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.encoder.normalize import FeatureScaler  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.operators.conditions import ConditionScaler  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402
from hgwm.transition.residuals import RESIDUALS_FILE, ResidualPools, sample_open_orders  # noqa: E402
from hgwm.transition.rollout import ensemble_rollout, rollout, summarise  # noqa: E402
from hgwm.transition.rollout_state import expand_state  # noqa: E402
from hgwm.transition.week_operators import (  # noqa: E402
    ModelOperators,
    RuleOperators,
    operator_context,
)
from hgwm.transition.world_inputs import WorldInputs  # noqa: E402
from hgwm.transition.world_operators import WorldOperators  # noqa: E402

TRAIN_LAST = 182
QUANTITIES = {   # quantity -> which SKUs it is meaningful for
    "on_hand": "all", "backlog": "finished", "in_transit": "supplied", "receipts": "supplied",
    "started": "made", "shipped": "finished", "shipped_cum": "finished"}
REPORT_HORIZONS = (1, 4, 8)


def sku_sets(net) -> dict[str, list[int]]:
    n = net.n
    return {"all": list(range(n)), "finished": net.finished_index.tolist(),
            "made": [i for i in range(n) if bool(net.is_make[i])],
            "supplied": [i for i in range(n) if not bool(net.is_finished[i])]}


def add_cumulative(series: dict) -> dict:
    return {**series, "shipped_cum": series["shipped"].cumsum(0)}


def run_seed(name: str, args, schema, patience, scaler, members_dirs, world_dirs=None, world_scalers=None,
             world_noise=None) -> list[dict]:
    world = HistoryWorld.load(ROOT, name, schema, patience, args.data_root)
    edges = {k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in world.tensors.edge_index.items()}
    const_y = world.constant_yield(TRAIN_LAST)
    loaded = {mode: [load_operator_model(d)[0] for d in dirs] for mode, dirs in members_dirs.items()}
    world_dirs = world_dirs or {}
    loaded_world = {mode: [load_operator_model(d)[0] for d in dirs] for mode, dirs in world_dirs.items()}
    inputs = (WorldInputs.build(world.rc, operator_context(world.rc), world.ds, world.tensors, schema, *world_scalers)
              if loaded_world else None)
    rule = RuleOperators(world.rc, const_y)
    sets, net = sku_sets(world.net), world.net
    H = args.horizon
    last = max(args.starts) + H
    actual = history_frame(world, range(min(args.starts) + 1, last + 1)).set_index(["week", "sku"])
    rows = []
    for t0 in args.starts:
        weeks = range(t0 + 1, t0 + H + 1)
        exo = {w: world.exogenous(w) for w in weeks}
        policy, start = world.schedule(weeks), world.state_at(t0, known_only=True)
        preds = {}
        for mode, models in loaded.items():
            gen = torch.Generator().manual_seed(zlib.crc32(f"{name}|{t0}|{mode}".encode()))
            ops = [ModelOperators(m, scaler, world.rc, const_y, edges, gen, learned_yield=args.learned_yield)
                   for m in models]
            preds[mode] = summarise(add_cumulative(ensemble_rollout(start, policy, exo, ops, args.samples, world.rc, H)))
        for mode, models in loaded_world.items():
            gen = torch.Generator().manual_seed(zlib.crc32(f"{name}|{t0}|{mode}".encode()))
            noise = (world_noise or {}).get(mode)
            ops = [WorldOperators(m, inputs, world.rc, const_y, gen, noise=noise) for m in models]
            prepare = None
            if noise is not None and noise.open_orders is not None:
                sup_of = torch.where(world.rc.po_rows, world.rc.supplier_matrix.argmax(-1), torch.tensor(-1))
                prepare = lambda s, sup_of=sup_of, noise=noise, gen=gen: sample_open_orders(   # noqa: E731
                    s, noise.open_orders, sup_of, gen)
            preds[mode] = summarise(add_cumulative(ensemble_rollout(start, policy, exo, ops, args.samples, world.rc, H,
                                                                    prepare)))
        r = rollout(expand_state(start, 1), policy, exo, rule, world.rc, H).series(world.rc)
        preds["rule"] = summarise(add_cumulative(r))
        for h, w in enumerate(weeks):
            act_w = actual.loc[w]
            cum = actual.loc[list(range(t0 + 1, w + 1))].groupby(level="sku")["shipped"].sum()
            for q, which in QUANTITIES.items():
                for i in sets[which]:
                    sku = net.skus[i]
                    a = float(cum[sku]) if q == "shipped_cum" else float(act_w.loc[sku, q])
                    for mode, p in preds.items():
                        rows.append({"dataset": name, "start": t0, "h": h + 1, "mode": mode, "quantity": q, "sku": sku,
                                     "actual": a, "mean": float(p[q]["mean"][h, i]), "p50": float(p[q]["p50"][h, i]),
                                     "p10": float(p[q]["p10"][h, i]),
                                     "p90": float(p[q]["p90"][h, i])})
    return rows


def report(df: pd.DataFrame) -> dict:
    out = {}
    df = df.assign(err=(df["p50"] - df["actual"]).abs(),
                   inside=(df["actual"] >= df["p10"] - 1e-9) & (df["actual"] <= df["p90"] + 1e-9))
    for (q, h, mode), g in df[df["h"].isin(REPORT_HORIZONS)].groupby(["quantity", "h", "mode"]):
        out.setdefault(q, {}).setdefault(f"h{h}", {})[mode] = {
            "mae_units": float(g["err"].mean()),
            "mae_pct_of_actual": float(100 * g["err"].sum() / max(g["actual"].abs().sum(), 1e-9)),
            "bias_units": float((g["mean"] - g["actual"]).mean()),
            "band_coverage": float(g["inside"].mean()) if mode != "rule" else None,
            "rows": int(len(g))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="*")
    ap.add_argument("--starts", nargs="*", type=int, default=list(range(183, 214)))
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "rollout"))
    ap.add_argument("--models", default=str(ROOT / "artifacts" / "operators"),
                    help="folder with scaler.json and mlp/<variant>/member_k")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--held-out", action="store_true", help="datasets never trained on: any start 31..221-H")
    ap.add_argument("--every", type=int, default=1, help="use every n-th start week")
    ap.add_argument("--variants", nargs="*", help="model folders under <models>/mlp (default: compact-16 as "
                    "'encoder' and features-only)")
    ap.add_argument("--learned-yield", action="store_true", help="variants use their yield head (6F.8)")
    ap.add_argument("--world", help="6F world-model folder (scaler_world.json, condition_scaler.json, mlp/)")
    ap.add_argument("--world-variants", nargs="*", default=["snapshot_full"], help="model folders under <world>/mlp")
    ap.add_argument("--gen-config", default="config/data_gen.yaml", help="generator config (customer patience)")
    ap.add_argument("--noise", action="store_true", help="world models sample operator residuals (6F.8b, "
                    "<world>/mlp/<variant>/residuals.json)")
    ap.add_argument("--persistent", type=float, default=None, help="override the residuals' persistent share")
    args = ap.parse_args(argv)
    if args.held_out and args.starts == list(range(183, 214)):
        args.starts = list(range(31, 222 - args.horizon))
    args.starts = args.starts[::args.every]
    first = 31 if args.held_out else 183
    if max(args.starts) + args.horizon > 221 or min(args.starts) < first:
        print(f"ERROR: start weeks must be >= {first} and start + horizon <= 221 (test weeks untouched)",
              file=sys.stderr)
        return 1
    names = args.seeds or sorted((p.name for p in (ROOT / args.data_root).glob("seed_*") if p.is_dir()),
                                 key=lambda n: int(n.split("_")[1]))
    schema = load_schema(ROOT / "config" / "network.yaml")
    patience = customer_patience(ROOT / args.gen_config)
    models = Path(args.models)
    scaler = FeatureScaler.load(models / "scaler.json") if (models / "scaler.json").exists() else None
    mlp = models / "mlp"
    if args.variants:
        members = {v: sorted((mlp / v).glob("member_*")) for v in args.variants}
    else:
        members = {"encoder": sorted((mlp / "compact-16").glob("member_*")),
                   "features-only": sorted((mlp / "features-only").glob("member_*"))}
    if not all(members.values()):
        print(f"ERROR: no trained members under {mlp}", file=sys.stderr)
        return 1
    world_members, world_scalers = {}, None
    if args.world:
        wdir = Path(args.world)
        world_members = {f"world:{v}": sorted((wdir / "mlp" / v).glob("member_*")) for v in args.world_variants}
        if not all(world_members.values()):
            print(f"ERROR: no world-model members under {wdir / 'mlp'}", file=sys.stderr)
            return 1
        world_scalers = (FeatureScaler.load(wdir / "scaler_world.json"),
                         ConditionScaler.load(wdir / "condition_scaler.json"))
    world_noise = {}
    if args.noise:
        for v in args.world_variants:
            pools = ResidualPools.load(Path(args.world) / "mlp" / v / RESIDUALS_FILE)
            world_noise[f"world:{v}"] = pools if args.persistent is None else pools.with_persistent(args.persistent)
    rows = []
    for name in names:
        t = time.time()
        rows += run_seed(name, args, schema, patience, scaler, members, world_members, world_scalers, world_noise)
        print(f"  {name}: {time.time() - t:.0f}s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "backtest_rows.parquet", index=False)
    rep = {"datasets": names, "starts": args.starts, "horizon": args.horizon, "samples": args.samples,
           "models": str(models), "held_out": args.held_out,
           "members": {k: [p.name for p in v] for k, v in {**members, **world_members}.items()},
           "world": args.world, "learned_yield": args.learned_yield, "noise": args.noise,
           "persistent": {k: v.persistent for k, v in world_noise.items()}, "metrics": report(df)}
    (out / "backtest_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for q, by_h in rep["metrics"].items():
        print(f"\n{q}")
        for h, by_mode in by_h.items():
            print(f"  {h}: " + " | ".join(
                f"{m} {v['mae_units']:.1f}u {v['mae_pct_of_actual']:.1f}%"
                + (f" cov {v['band_coverage']:.0%}" if v["band_coverage"] is not None else "")
                for m, v in by_mode.items()))
    print(f"\nWrote {out / 'backtest_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
