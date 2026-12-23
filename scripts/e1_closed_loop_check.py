"""E1: the logged policy (P00) run closed loop, its errors next to the section 13.2 back-test.

    python scripts/e1_closed_loop_check.py                                   # all datasets and starts
    python scripts/e1_closed_loop_check.py --datasets seed_3 --starts 100 --paths 4 --out <dir>  # smoke

From the same start weeks, with the same copies, paths and noise:
  closed_loop   every week P00 decides from the model's predicted state.
                Truth = the generator running P00 from the same start (paired random draws).
  replay        the actual decisions are replayed (as in 13.2). Truth = the logged history.
  policy_gap    the generator's P00 run against the logged history: how far the policy code
                itself is from the log (order timing and the S&OP replay), no model involved.
  best_possible_estimated  as best_possible, but each supplier's hidden reliability is replaced
                by an estimate from the goods receipts up to the start (--realistic-floor)
  replay_p00    the models replay the generator's own P00 decisions (plans, orders, expedites).
                Truth = the generator's P00 run, as in closed_loop. closed_loop minus replay_p00 is
                what deciding on predicted states costs, with the same truth.
  best_possible the generator itself running P00 with new luck after the start and a new fate for
                the orders open at the start (--floor paths; hgwm.policy.luck_floor): the error left
                when only what a planner could not know at the start is unknown.
                Both best_possible floors exist for replay_p00 too: the generator with new luck but
                P00's decisions given (hgwm.datagen.fixed_run). Model error there minus that floor
                is the best estimate of the training gap.
closed_loop minus replay is what deciding on predicted states costs. Section 13.2 is replay too, but
on other start weeks (46 per dataset), up to 8 weeks, with the noise file off.

Writes closed_loop_rows.parquet, closed_loop_errors.csv, closed_loop_table.csv, run_manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e2_rank_policies import DEFAULT_CONFIG, ModelSet, start_weeks  # noqa: E402

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.datagen.fixed_run import decisions_of, run_fixed  # noqa: E402
from hgwm.datagen.policy_run import base_run, run_policy, seed_context  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.closed_loop import model_policy_run, path_generator  # noqa: E402
from hgwm.policy.closed_loop_check import QUANTITIES, compare, error_table, item_sets, path_summary  # noqa: E402
from hgwm.policy.luck_floor import (estimate_reliability, estimated_trace, po_trace, redraw_luck,  # noqa: E402
                                    refate_open_orders, with_reliability)  # noqa: E402
from hgwm.policy.policies import load_policies  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402
from hgwm.transition.inputs import ActionSchedule, WeekActions  # noqa: E402
from hgwm.transition.rollout import rollout  # noqa: E402
from hgwm.transition.rollout_state import DTYPE  # noqa: E402
from hgwm.transition.rollout_state import expand_state  # noqa: E402

HORIZONS = (1, 4, 8, 13)
PAPER_REPORT = ROOT / "artifacts" / "rollout_6f" / "backtest_report.json"          # section 13.2
PAPER_MODES = {"hgwm": "world:snapshot_full", "features_only": "features-only", "fixed_rule": "rule"}


def p00_schedule(records: pd.DataFrame, net) -> ActionSchedule:
    """The generator P00 run's decisions (plans, orders, expedites) as a fixed schedule."""
    out = {}
    for t, g in records.groupby("week"):
        g = g.set_index("sku")
        vec = lambda col: torch.tensor([float(g[col].get(s, 0.0)) for s in net.skus], dtype=DTYPE)  # noqa: E731
        exp = tuple((net.index(s), int(w)) for s, ws in g["expedited_placed"].items() for w in ws)
        out[int(t)] = WeekActions(vec("plan"), vec("ordered"), exp)
    return ActionSchedule(out)


def replay_records(start, ms: ModelSet, samples: int, world: HistoryWorld, exo, horizon: int, dataset: str,
                   separate_draws: bool = False, policy: ActionSchedule | None = None) -> pd.DataFrame:
    """Fixed decisions rolled forward (default: the logged ones): one row per (path, h, sku).
    `separate_draws`: every copy gets its own random numbers (scripts/e1_draws_test.py)."""
    policy = policy or world.schedule(range(start.week + 1, start.week + horizon + 1))
    frames = []
    for m in range(ms.members):
        gen = path_generator(dataset, start.week, m if separate_draws else None)
        batched = expand_state(start, samples)
        if ms.prepare is not None:
            batched = ms.prepare(batched, gen, m)
        series = rollout(batched, policy, exo, ms.make(m, gen), world.rc, horizon).series(world.rc)
        idx = pd.MultiIndex.from_product([range(1, horizon + 1), range(m * samples, (m + 1) * samples),
                                          world.net.skus], names=["h", "path", "sku"])
        frames.append(pd.DataFrame({q: series[q].numpy().reshape(-1) for q in QUANTITIES}, index=idx).reset_index())
    return pd.concat(frames, ignore_index=True)


def add_floors(add, args, ctx, gen_cfg, rule, base, trace, world, seed: int, t0: int, H: int, gen: pd.DataFrame):
    """The generator with new luck: P00 re-decides (closed_loop) and P00's decisions of the true run
    given (replay_p00). Same luck in both, so the two floors differ only by the decisions."""
    kinds = [("best_possible", ctx, trace)]
    if args.realistic_floor:
        otif = estimate_reliability(world.ds.table("tx_goods_receipts"), trace, ctx, t0)
        kinds.append(("best_possible_estimated", with_reliability(ctx, t0, otif),
                      estimated_trace(trace, base.snapshots[t0], ctx, otif)))
    given = decisions_of(gen.to_dict("records"))
    for label, c, tr in kinds:
        closed, fixed = [], []
        for k in range(args.floor):
            fair, _ = refate_open_orders(base.snapshots[t0], tr, t0, c, np.random.default_rng([seed, t0, k, 104729]))
            lucky = redraw_luck(c, gen_cfg, t0, k, seed)
            fixed.append(pd.DataFrame(run_fixed(lucky, fair, t0, H, rule, base, given)).assign(path=k))
            if not args.fixed_floor_only:
                closed.append(pd.DataFrame(run_policy(lucky, fair, t0, H, rule, base)[0]).assign(path=k))
        for run, frames in (("closed_loop", closed), ("replay_p00", fixed)):
            if frames:
                add(run, label, t0, pd.concat(frames).assign(h=lambda d: d["week"] - t0), gen)


def run_dataset(name: str, starts, args, cfg, gen_cfg, calib, rule, schema, patience) -> tuple[list, dict]:
    H, draws = cfg["horizon_weeks"], cfg.get("draws", "shared")
    ctx = seed_context(gen_cfg, calib, int(name.split("_")[1]))
    base = base_run(ctx, starts, last_week=max(starts) + H)
    world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
    const_y, sets = world.constant_yield(cfg["train_last_week"]), item_sets(world.net)
    trace = po_trace(gen_cfg, calib, int(name.split("_")[1])) if args.floor else None
    models = {m: ModelSet(m, cfg["models"][m], world, schema, const_y, args.copies) for m in args.models}
    out = []

    def add(run: str, model: str, t0: int, records: pd.DataFrame, truth: pd.DataFrame) -> None:
        out.append(compare(path_summary(records), truth, sets).assign(run=run, model=model, dataset=name, start=t0))

    for t0 in starts:
        t = time.perf_counter()
        start = world.state_at(t0, known_only=True)
        weeks = range(t0 + 1, t0 + H + 1)
        exo = {w: world.exogenous(w) for w in weeks}
        history = history_frame(world, weeks).assign(h=lambda d: d["week"] - t0, path=0)
        gen = pd.DataFrame(run_policy(ctx, base.snapshots[t0], t0, H, rule, base)[0]).assign(
            h=lambda d: d["week"] - t0, path=0)
        add("policy_gap", "generator", t0, gen, history)
        if args.floor:
            add_floors(add, args, ctx, gen_cfg, rule, base, trace, world, int(name.split("_")[1]), t0, H, gen)
        pctx = replace(ctx, policy=replace(rule, anchor_week=t0 + 1))
        for m, ms in models.items():
            n = ms.paths(args.paths)
            closed = pd.DataFrame(model_policy_run(
                start, ms.make, ms.members, n, pctx, base, base.snapshots[t0], exo, world.rc, H, name,
                cfg["allocation_mode"], ms.prepare, plan_columns=ms.kind == "world", draws=draws)).assign(h=lambda d: d["week"] - t0)
            add("closed_loop", m, t0, closed, gen)
            add("replay", m, t0, replay_records(start, ms, n, world, exo, H, name, draws == "separate"), history)
            add("replay_p00", m, t0, replay_records(start, ms, n, world, exo, H, name, draws == "separate",
                                                    p00_schedule(gen, world.net)), gen)
        print(f"  {name} start {t0}: {time.perf_counter() - t:.0f}s", flush=True)
    return out, {m: {"version": ms.version, "trained": ms.trained, "used": ms.members} for m, ms in models.items()}


def paper_rows() -> pd.DataFrame:
    """Section 13.2's published numbers (3 copies, noise off)."""
    if not PAPER_REPORT.exists():
        print(f"WARNING: {PAPER_REPORT} missing: no section 13.2 columns", file=sys.stderr)
        return pd.DataFrame(columns=["run", "model", "quantity", "h", "error_pct"])
    metrics = json.loads(PAPER_REPORT.read_text(encoding="utf-8"))["metrics"]
    return pd.DataFrame([{"run": "section_13_2", "model": m, "quantity": q, "h": h,
                          "error_pct": metrics[q][f"h{h}"][mode]["mae_pct_of_actual"]}
                         for m, mode in PAPER_MODES.items() for q in QUANTITIES for h in HORIZONS
                         if mode in metrics.get(q, {}).get(f"h{h}", {})])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--starts", nargs="*", type=int)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--copies", type=int)
    ap.add_argument("--paths", type=int, default=20, help="paths per copy")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e1_closed_loop"))
    ap.add_argument("--floor", type=int, default=20, help="generator paths with new luck (0 = skip)")
    ap.add_argument("--realistic-floor", action="store_true",
                    help="also best_possible_estimated: supplier reliability estimated from receipts, not known")
    ap.add_argument("--fixed-floor-only", action="store_true",
                    help="no models: only the floors with P00's decisions given (run replay_p00)")
    ap.add_argument("--combine", nargs="*", help="only merge finished part folders (runs split by dataset) into --out")
    args = ap.parse_args(argv)
    if args.combine:
        return combine([Path(p) for p in args.combine], Path(args.out))
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    args.models, args.copies = args.models or list(cfg["models"]), args.copies or cfg["copies"]
    if args.fixed_floor_only:
        args.models = []
        if not args.floor:
            print("ERROR: --fixed-floor-only needs --floor above 0", file=sys.stderr)
            return 1
    starts = start_weeks(cfg, cfg["datasets"])
    datasets = args.datasets or cfg["datasets"]
    sw = cfg["start_weeks"]
    if args.starts and not all(sw["first"] <= s <= sw["last_allowed"] for s in args.starts):
        print(f"ERROR: start weeks must be in {sw['first']}..{sw['last_allowed']} (test weeks untouched)",
              file=sys.stderr)
        return 1
    if set(datasets) - set(cfg["datasets"]) or set(args.models) - set(cfg["models"]):
        print("ERROR: unknown dataset or model (see the config)", file=sys.stderr)
        return 1
    gen_cfg = load_generator_config(ROOT / cfg["generator_config"])
    calib = load_calibration(ROOT / cfg["calibration"], gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    pol = ROOT / cfg["policies"]
    rule = load_policies(pol if pol.exists() else ROOT / "Vizuara" / cfg["policies"])["P00"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts, info, used = [], {}, {}
    for name in datasets:
        used[name] = args.starts or starts[name]
        got, info = run_dataset(name, used[name], args, cfg, gen_cfg, calib, rule, schema, patience)
        parts += got
        pd.concat(parts, ignore_index=True).to_parquet(out / "closed_loop_rows.parquet", index=False)
    write_tables(pd.concat(parts, ignore_index=True), out)
    (out / "run_manifest.json").write_text(json.dumps(
        {"policy": "P00", "horizon": cfg["horizon_weeks"], "starts": used, "copies": args.copies,
         "draws": cfg.get("draws", "shared"),
         "paths_per_copy": args.paths, "best_possible_paths": args.floor, "models": info}, indent=2), encoding="utf-8")
    return 0


def write_tables(rows: pd.DataFrame, out: Path) -> None:
    errors = pd.concat([error_table(rows, HORIZONS), paper_rows()], ignore_index=True)
    errors.to_csv(out / "closed_loop_errors.csv", index=False)
    table = errors.pivot_table(index=["model", "quantity", "h"], columns="run", values="error_pct").round(1)
    table.to_csv(out / "closed_loop_table.csv")
    if "mean_error_pct" in errors.columns:
        cols = ["error_pct", "mean_error_pct", "mean_bias_pct", "coverage", "shortage_score", "shortage_base"]
        back = errors[(errors["quantity"] == "backlog") & errors["run"].isin(["closed_loop", "replay", "replay_p00"])]
        back.pivot_table(index=["run", "h"], columns="model", values=cols).round(3).to_csv(out / "backlog_table.csv")
        summary = errors[errors["run"] == "closed_loop"].pivot_table(
            index=["quantity", "h"], columns="model", values=["error_pct", "mean_error_pct"]).round(1)
        summary.columns = [f"{m} {'median' if v == 'error_pct' else 'mean'}" for v, m in summary.columns]
        summary.sort_index(axis=1).to_csv(out / "e1_summary.csv")
    print("\nError of the median path, % of the truth\n" + table.to_string(na_rep="-"))
    print(f"\nWrote {out / 'closed_loop_table.csv'}")


def combine(parts: list[Path], out: Path) -> int:
    """Merge part folders run with the same settings: split by dataset, or by model on the same starts.
    A (run, model) pair found in several parts (e.g. policy_gap) is taken from the first part only.
    `draws` only concerns the model copies: parts with other draws may supply generator and floor rows."""
    mans = [json.loads((p / "run_manifest.json").read_text(encoding="utf-8")) for p in parts]
    keys = ("policy", "horizon", "copies", "paths_per_copy", "draws")
    if any({k: m.get(k) for k in keys if k != "draws"} != {k: mans[0].get(k) for k in keys if k != "draws"} for m in mans):
        print("ERROR: the parts were run with different settings", file=sys.stderr)
        return 1
    starts, models, frames, seen = {}, {}, [], set()
    for p, m in zip(parts, mans):
        for d, s in m["starts"].items():
            if starts.setdefault(d, s) != s:
                print(f"ERROR: {d} has different start weeks in {p}", file=sys.stderr)
                return 1
        for name, info in m["models"].items():
            if models.setdefault(name, info) != info:
                print(f"ERROR: model {name} differs between parts", file=sys.stderr)
                return 1
        rows = pd.read_parquet(p / "closed_loop_rows.parquet")
        pairs = set(map(tuple, rows[["run", "model", "dataset"]].drop_duplicates().to_numpy()))
        keep = rows[[(r, mo, d) not in seen for r, mo, d in zip(rows["run"], rows["model"], rows["dataset"])]]
        if m.get("draws") != mans[0].get("draws") and keep["model"].isin(list(m["models"])).any():
            print(f"ERROR: {p} would add model rows run with draws={m.get('draws')}", file=sys.stderr)
            return 1
        seen |= pairs
        frames.append(keep)
    rows = pd.concat(frames, ignore_index=True)
    if rows.duplicated(["run", "model", "dataset", "start", "h", "sku", "quantity"]).any():
        print("ERROR: the parts overlap", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "closed_loop_rows.parquet", index=False)
    write_tables(rows, out)
    floors = {m.get("best_possible_paths", 0) for m in mans} - {0}
    (out / "run_manifest.json").write_text(json.dumps(
        {**{k: mans[0][k] for k in keys}, "starts": starts, "models": models,
         "best_possible_paths": max(floors) if floors else 0,
         "best_possible": "new luck after the start and a new fate for open orders (fair floor)",
         "parts": [str(p) for p in parts]}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
