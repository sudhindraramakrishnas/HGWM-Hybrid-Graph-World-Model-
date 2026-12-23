"""Why does HGWM understate backlog? Four tests on the training datasets (0-2), P00 only.

    python scripts/backlog_diagnosis.py --stage base --datasets seed_0 --out artifacts/backlog_diagnosis/base_0

Reference: the generator with new luck after the start (20 draws, hgwm.policy.luck_floor), so averages
are compared with averages. HGWM: 5 copies x 4 paths. Modes: `closed` (P00 re-decides on each side)
and `fixed` (the decisions of the generator's P00 run given to both).
  base       chain and spread: both modes, nothing swapped (+ `recorded_fates`: E1's way, where a
             shortfall that history did not have always waits)
  swaps      fixed and closed: one part at a time from the generator's rule (hgwm.policy.truth_swap)
  fixes      closed: candidate fixes (hgwm.operators.lateness, scripts/fit_lateness.py) one by one and
             together, the delay head before its retraining, and both causes swapped at once
  reactions  closed: no expedites / no safety-stock boosts, on both sides
Starts: 4 per dataset in the validation weeks (183-204), 6 in training weeks (flag `split`).
Writes paths.parquet: one row per run, path, week and item. Scores: scripts/backlog_diagnosis_report.py
"""
from __future__ import annotations

import argparse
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

from e1_closed_loop_check import p00_schedule  # noqa: E402
from e2_rank_policies import DEFAULT_CONFIG, ModelSet  # noqa: E402

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.datagen.fixed_run import decisions_of, run_fixed  # noqa: E402
from hgwm.datagen.policy_run import base_run, run_policy, seed_context  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.operators.lateness import LATENESS_FILE, Lateness  # noqa: E402
from hgwm.policy.closed_loop import path_generator  # noqa: E402
from hgwm.policy.luck_floor import po_trace, redraw_luck, refate_open_orders  # noqa: E402
from hgwm.policy.planner import ModelPlanner  # noqa: E402
from hgwm.policy.policies import load_policies  # noqa: E402
from hgwm.policy.truth_swap import PARTS, TruthSwap, rule_fates, swap_open  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience  # noqa: E402
from hgwm.transition.rollout_state import expand_state  # noqa: E402
from hgwm.transition.step import world_model_step  # noqa: E402
from hgwm.transition.week_operators import WeekValues  # noqa: E402

COPIES, PATHS = 5, 4
OLD_HEAD = "artifacts/_diag_old_head"      # the copies before the delay retraining, with their open-order odds
COLS = ["ordered", "receipts", "started", "on_hand", "shipped", "shortfall", "cancelled", "backlog"]
# name -> parts swapped (open_orders / open_lots: the orders and lots open at the start)
SWAPS = {"alloc": ("alloc",), "make": ("make",), "yield": ("yield",), "lots": ("lots", "open_lots"),
         "supply": ("delay", "fill", "open_orders"), "delay_new": ("delay",), "fill_new": ("fill",),
         "open_orders": ("open_orders",), "all": PARTS + ("open_orders", "open_lots")}
CLOSED_SWAPS = ("make", "lots", "supply", "all")


def fix_specs(spec: dict) -> dict[str, dict]:
    """Candidate name -> HGWM's config with only that fix switched on."""
    fitted = Lateness.load(ROOT / spec["dir"] / "mlp" / spec["variant"] / LATENESS_FILE)
    shift = fitted.notes["suppliers"]["late_shift_to_match"]
    kinds = {"late_lots": Lateness(fitted.lots), "linked": Lateness(None, fitted.patches),
             "level": Lateness(late_shift=shift), "lots_linked": Lateness(fitted.lots, fitted.patches),
             "lots_linked_level": Lateness(fitted.lots, fitted.patches, shift)}
    plain = {k: v for k, v in spec.items() if k != "lateness"}
    return {**{k: {**plain, "lateness": v} for k, v in kinds.items()}, "old_head": {**plain, "dir": OLD_HEAD}}


def starts_of(seed: int) -> list[tuple[int, str]]:
    return [(183 + 7 * j, "validation") for j in range(4)] + [(31 + 7 * seed + 24 * j, "training") for j in range(6)]


def hgwm_run(ms, start, parts, mode, ctxs, planner_ctx, fair, base, snap, t0, H, exo, world, name, gen,
             recorded_fates=False) -> pd.DataFrame:
    """All copies x paths of HGWM; `ctxs[k]`, `fair[k]`: the generator context and start of path k."""
    net, rc, frames = world.net, world.rc, []
    fin = net.finished_index
    ops_parts = [p for p in parts if p in PARTS]
    schedule = p00_schedule(gen, net) if mode == "fixed" else None
    usual = {t: dict(zip(g["sku"], g["usual_order"])) for t, g in gen.groupby("week")}
    for m in range(COPIES):
        g = path_generator(name, t0, m)
        state = ms.prepare(expand_state(start, PATHS), g, m)
        sl = slice(m * PATHS, (m + 1) * PATHS)
        if {"open_orders", "open_lots"} & set(parts):
            state = swap_open(state, fair[sl], net, "open_orders" in parts, "open_lots" in parts)
        planner = ModelPlanner(planner_ctx, base, net, net.lines, snap, PATHS) if mode == "closed" else None
        ops = TruthSwap(ms.make(m, g), ops_parts, ctxs[sl], snap, base, t0, net,
                        (lambda b, k: planner.usual[b]) if planner else (lambda b, k: usual[k]))
        recent = [dict(snap.recent_short) for _ in range(PATHS)]
        for k in range(t0 + 1, t0 + H + 1):
            x = exo[k]
            if planner:
                actions, fates = planner.decide(state, k, x, WeekValues.of(x, rc).capacity)
            else:
                actions, fates = schedule(state, k), rule_fates(ctxs[sl], net, k, recent)
            nxt, fl, _ = world_model_step(state, actions, x if recorded_fates else replace(x, fate_split=fates), ops, rc)
            state = replace(nxt, overrides=planner.observe(nxt, fl, k)) if planner else nxt
            short = torch.zeros_like(fl.started).index_copy(-1, fin, fl.new_backlog)
            memory = planner_ctx.cfg.demand.customer_memory
            for b in range(PATHS):
                for f, s in enumerate(net.finished):
                    recent[b][s] = (recent[b].get(s, ()) + (int(fl.new_backlog[b, f] > 0.5),))[-memory.weeks:]
            vals = {"ordered": fl.ordered, "receipts": fl.receipts, "started": fl.started, "on_hand": state.wm.on_hand,
                    "shipped": fl.shipped, "shortfall": short,
                    "cancelled": torch.zeros_like(short).index_copy(-1, fin, fl.cancelled),
                    "backlog": torch.zeros_like(short).index_copy(-1, fin, state.wm.backlog.total())}
            frames.append(pd.DataFrame({"h": k - t0, "path": np.repeat(np.arange(PATHS) + m * PATHS, net.n),
                                        "sku": list(net.skus) * PATHS,
                                        **{c: v.expand(PATHS, net.n).numpy().reshape(-1) for c, v in vals.items()}}))
    return pd.concat(frames)


def with_reaction_off(ctx, base, what: str):
    """The generator context (and logged S&OP) without expedites / without safety-stock boosts."""
    cfg = ctx.cfg
    if what == "no_expedites":
        ops = cfg.operations
        cfg = cfg.model_copy(update={"operations": ops.model_copy(
            update={"expedite": ops.expedite.model_copy(update={"probability": 0.0})})})
        base = replace(base, sop={t: replace(f, expedite_skus=()) for t, f in base.sop.items()})
    elif what == "no_boosts":
        inv = cfg.inventory
        cfg = cfg.model_copy(update={"inventory": inv.model_copy(
            update={"overreaction": inv.overreaction.model_copy(update={"boost": 0.0})})})
    return replace(ctx, cfg=cfg), base


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("base", "swaps", "fixes", "reactions"), required=True)
    ap.add_argument("--datasets", nargs="+", default=["seed_0", "seed_1", "seed_2"], choices=["seed_0", "seed_1", "seed_2"])
    ap.add_argument("--starts", type=int, help="only the first N starts of each dataset (smoke test)")
    ap.add_argument("--only", nargs="*", help="only these swaps")
    ap.add_argument("--modes", nargs="*", default=["fixed", "closed"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    gen_cfg = load_generator_config(ROOT / cfg["generator_config"])
    calib = load_calibration(ROOT / cfg["calibration"], gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    pol = ROOT / cfg["policies"]
    rule = load_policies(pol if pol.exists() else ROOT / "Vizuara" / cfg["policies"])["P00"]
    H, out = cfg["horizon_weeks"], []
    for name in a.datasets:
        seed = int(name.split("_")[1])
        starts = starts_of(seed)[:a.starts]
        ctx = seed_context(gen_cfg, calib, seed)
        base = base_run(ctx, [s for s, _ in starts], last_week=max(s for s, _ in starts) + H)
        world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
        trace = po_trace(gen_cfg, calib, seed)
        const_y = world.constant_yield(cfg["train_last_week"])
        plain = {k: v for k, v in cfg["models"]["hgwm"].items() if k != "lateness"}
        ms = ModelSet("hgwm", plain, world, schema, const_y, COPIES)
        fixes = {k: ModelSet("hgwm", s, world, schema, const_y, COPIES) for k, s in fix_specs(plain).items()
                 if not a.only or k in a.only} if a.stage == "fixes" else {}
        for t0, split in starts:
            tic, snap = time.perf_counter(), base.snapshots[t0]
            exo = {w: world.exogenous(w) for w in range(t0 + 1, t0 + H + 1)}
            start = world.state_at(t0, known_only=True)
            gen = pd.DataFrame(run_policy(ctx, snap, t0, H, rule, base)[0])
            given = decisions_of(gen.to_dict("records"))
            n = COPIES * PATHS
            fair = [refate_open_orders(snap, trace, t0, ctx, np.random.default_rng([seed, t0, k, 104729]))[0]
                    for k in range(n)]
            luck = [redraw_luck(ctx, gen_cfg, t0, k, seed) for k in range(n)]

            def keep(side, mode, variant, df):
                df = df if "h" in df else df.assign(h=df["week"] - t0)
                out.append(df[["h", "path", "sku", *COLS]].astype({c: "float32" for c in COLS}).assign(
                    side=side, mode=mode, variant=variant, dataset=name, start=t0, split=split))

            def generator(mode, luck_, base_):
                runs = [run_fixed(luck_[k], fair[k], t0, H, rule, base_, given) if mode == "fixed"
                        else run_policy(luck_[k], fair[k], t0, H, rule, base_)[0] for k in range(n)]
                return pd.concat([pd.DataFrame(r).assign(path=k) for k, r in enumerate(runs)])

            def hgwm(mode, parts=(), planner_ctx=ctx, base_=base, recorded=False, ms=ms):
                p = lambda c: replace(c, policy=replace(rule, anchor_week=t0 + 1))       # noqa: E731
                return hgwm_run(ms, start, parts, mode, [p(c) for c in luck], p(planner_ctx), fair, base_, snap, t0, H,
                                exo, world, name, gen, recorded)

            if a.stage == "base":
                for mode in a.modes:
                    keep("generator", mode, "base", generator(mode, luck, base))
                    keep("hgwm", mode, "base", hgwm(mode))
                keep("hgwm", "fixed", "recorded_fates", hgwm("fixed", recorded=True))
            elif a.stage == "swaps":
                for mode in a.modes:
                    for v, parts in SWAPS.items():
                        if (a.only and v not in a.only) or (mode == "closed" and v not in CLOSED_SWAPS):
                            continue
                        keep("hgwm", mode, v, hgwm(mode, parts))
            elif a.stage == "fixes":
                for v, m in fixes.items():
                    keep("hgwm", "closed", v, hgwm("closed", ms=m))
                if not a.only or "truth_lots_supply" in a.only:
                    keep("hgwm", "closed", "truth_lots_supply", hgwm("closed", SWAPS["lots"] + SWAPS["supply"]))
            else:
                for what in ("no_expedites", "no_boosts"):
                    c, b_ = with_reaction_off(ctx, base, what)
                    keep("generator", "closed", what, generator("closed", [with_reaction_off(x, base, what)[0] for x in luck], b_))
                    keep("hgwm", "closed", what, hgwm("closed", planner_ctx=c, base_=b_))
            print(f"{name} start {t0} ({split}): {time.perf_counter() - tic:.0f}s", flush=True)
            Path(a.out).mkdir(parents=True, exist_ok=True)
            pd.concat(out).to_parquet(Path(a.out) / "paths.parquet", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
