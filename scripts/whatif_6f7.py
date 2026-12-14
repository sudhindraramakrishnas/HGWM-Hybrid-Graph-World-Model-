"""Phase 6F.7: what-if test - does the model's scenario effect match the generator's?

    python scripts/whatif_6f7.py                                  # 3 scenarios x seeds 3-7 x 3 starts
    python scripts/whatif_6f7.py --seeds 3 --scenarios line2_outage --per-seed 1 --samples 5

For each scenario type, held-out seed and start week t0 (chosen clear of the seed's own related
events), the generator re-runs the seed with the change added (data_scenarios/<type>_t<t0>/seed_k).
History up to t0 is identical (checked). Then, from the known-only state at t0, 8 weeks:
  base          base world, its actual decisions and inputs
  (a) scenario  scenario world, ITS actual decisions (the generator's planner reacted) and inputs,
                plus the stated changes that have no input (late / short deliveries)
  (b) frozen    base world, base decisions, inputs edited by apply_scenario (nobody reacts; no
                ground truth - the unmitigated impact)
Effects are paired: scenario path - base path with the same random numbers. Ground truth for (a):
scenario actuals - base actuals. Models: the world model (snapshot_full, calibrated bands), A
(features-only, learned yield) and the fixed rules.

Writes <out>/whatif_rows.parquet and whatif_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.datagen.calibration import load_calibration
from hgwm.datagen.config import DEMAND_EVENTS, SUPPLIER_EVENTS, load_generator_config
from hgwm.encoder.normalize import FeatureScaler
from hgwm.graph.schema import RES, SUP, load_schema
from hgwm.operators.conditions import ConditionScaler
from hgwm.operators.model import load_operator_model
from hgwm.scenarios.apply import (
    ScenarioIndex,
    ScenarioOperators,
    apply_scenario,
    delay_open_orders,
)
from hgwm.scenarios.ground_truth import (
    build_scenario_dataset,
    seed_calendar,
    start_differences,
)
from hgwm.scenarios.measures import accepted, scenario_report
from hgwm.scenarios.spec import (
    Scenario,
    demand_change,
    late_deliveries,
    line_outage,
    supplier_delay,
)
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame
from hgwm.transition.residuals import RESIDUALS_FILE, ResidualPools, sample_open_orders
from hgwm.transition.rollout import ensemble_rollout
from hgwm.transition.week_operators import (
    ModelOperators,
    RuleOperators,
    operator_context,
)
from hgwm.transition.world_inputs import WorldInputs
from hgwm.transition.world_operators import WorldOperators

TRAIN_LAST = 182
FIRST_START, LAST_WEEK = 40, 221            # held-out seeds; test weeks (222+) untouched
GUARD = 4                                   # weeks kept clear of related events around the window
AGRI = ("A", "A2", "A3", "A4", "A5", "A6")
QUANTITIES = {"on_hand": "all", "backlog": "finished", "in_transit": "supplied", "receipts": "supplied",
              "started": "made", "shipped": "finished"}

# type -> (changes for start t0, primary quantity, related event types and targets to keep clear of)
SCENARIOS = {
    "line2_outage": (lambda t0: (line_outage("Line2", t0 + 1, 2, 0.5),), "started",
                     (("line_outage",), ("Line2",))),
    "s4_late": (lambda t0: (late_deliveries("S4", t0 + 1, 4, 2),), "receipts",
                (SUPPLIER_EVENTS, ("S4",))),
    "agri_spike": (lambda t0: (demand_change(AGRI, t0 + 1, 2, 0.5),), "shipped",
                   (DEMAND_EVENTS, AGRI)),
    # 6F.7b: every S4 delivery due in weeks t0+1..t0+4 (open or new) arrives 2 weeks late; scored on
    # the knock-on (primary: "knock-on"), receipts of S4's parts only as a check
    "s4_delay": (lambda t0: (supplier_delay("S4", t0 + 1, 4, 2),), "knock-on",
                 (SUPPLIER_EVENTS, ("S4",))),
}
SUPPLIER_SCENARIOS = ("s4_late", "s4_delay")


def supplier_parts(world, supplier: str) -> set[str]:
    idx = ScenarioIndex.from_world(world)
    return {s for s, sup in zip(idx.skus, idx.supplier_of) if sup == supplier}


def users_of(world, parts: set[str]) -> set[str]:
    """Every item built (directly or further up the bill of materials) from `parts`."""
    bom = world.ds.table("mdm_bom")
    found, frontier = set(), set(parts)
    while frontier:
        parents = set(bom.loc[bom["child_sku"].isin(frontier), "parent_sku"]) - found
        found |= parents
        frontier = parents
    return found


def primary_cells(kind: str, world) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """(primary cells, check cells) as (quantity, SKU) pairs."""
    net = world.net
    if kind == "line2_outage":
        r = list(net.lines).index("Line2")
        skus = {s for i, s in enumerate(net.skus) if bool(net.is_make[i]) and float(net.line_of[i, r]) > 0}
        return {("started", s) for s in skus}, set()
    if kind == "s4_late":
        return {("receipts", s) for s in supplier_parts(world, "S4")}, set()
    if kind == "s4_delay":
        parts = supplier_parts(world, "S4")
        users = users_of(world, parts)
        made = {s for i, s in enumerate(net.skus) if bool(net.is_make[i])}
        fin = {s for i, s in enumerate(net.skus) if bool(net.is_finished[i])}
        cells = ({("started", s) for s in users & made} | {("on_hand", s) for s in users}
                 | {(q, s) for s in users & fin for q in ("shipped", "backlog")})
        return cells, {("receipts", s) for s in parts}
    return {("shipped", s) for s in AGRI}, set()


def busy_weeks(kind: str, calendar, data_dir: Path) -> set[int]:
    """Weeks touched by the seed's own events of the related types and targets (+ hidden sub-tier
    episodes for a supplier scenario)."""
    types, targets = SCENARIOS[kind][2]
    weeks: set[int] = set()
    for e in calendar:
        if e.type in types and set(e.targets) & set(targets):
            end = e.week_start if e.shape == "step" else e.week_end
            weeks |= set(range(e.week_start - e.announced_weeks, end + 1))
    sub = data_dir / "diagnostics_subtier.csv"
    if kind in SUPPLIER_SCENARIOS and sub.exists():
        d = pd.read_csv(sub)
        for r in d[d["supplier"].isin(targets)].itertuples(index=False):
            weeks |= set(range(int(r.week_start), int(r.week_end) + 1))
    return weeks


def pick_starts(busy: set[int], n: int, horizon: int) -> list[int]:
    """n start weeks, one per equal part of the allowed range, nearest its middle, whose window
    [t0 - GUARD, t0 + horizon + GUARD] has none of the busy weeks."""
    lo, hi = FIRST_START, LAST_WEEK - horizon
    ok = [t for t in range(lo, hi + 1) if not busy & set(range(t - GUARD, t + horizon + GUARD + 1))]
    edges = np.linspace(lo, hi + 1, n + 1)
    out = []
    for a, b in pairwise(edges):
        part = [t for t in ok if a <= t < b]
        if part:
            mid = (a + b) / 2
            out.append(min(part, key=lambda t: (abs(t - mid), t)))
    while len(out) < n:                       # a part had no clear week: the clear week farthest from the rest
        rest = [t for t in ok if t not in out]
        if not rest:
            break
        out.append(max(rest, key=lambda t: (min(abs(t - u) for u in out) if out else 0, -t)))
    return sorted(out)


class Models:
    def __init__(self, args):
        wdir = Path(args.world)
        self.world = [load_operator_model(d)[0] for d in sorted((wdir / "mlp" / args.world_variant).glob("member_*"))]
        self.scalers = (FeatureScaler.load(wdir / "scaler_world.json"),
                        ConditionScaler.load(wdir / "condition_scaler.json"))
        self.noise = ResidualPools.load(wdir / "mlp" / args.world_variant / RESIDUALS_FILE)
        adir = Path(args.models)
        self.a = [load_operator_model(d)[0] for d in sorted((adir / "mlp" / args.a_variant).glob("member_*"))]
        self.a_scaler = FeatureScaler.load(adir / "scaler.json") if (adir / "scaler.json").exists() else None
        if not self.world or not self.a:
            raise FileNotFoundError("no trained members found")


def run_mode(mode: str, models: Models, world, inputs, start, policy, exo, scenario, index, const_y, key: str,
             samples: int, horizon: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(zlib.crc32(key.encode()))
    prepare = None
    if mode == "world":
        ops = [WorldOperators(m, inputs, world.rc, const_y, gen, noise=models.noise) for m in models.world]
        sup_of = torch.where(world.rc.po_rows, world.rc.supplier_matrix.argmax(-1), torch.tensor(-1))
        prepare = lambda s: sample_open_orders(s, models.noise.open_orders, sup_of, gen)
    elif mode == "A":
        edges = {k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in world.tensors.edge_index.items()}
        ops = [ModelOperators(m, models.a_scaler, world.rc, const_y, edges, gen, learned_yield=True) for m in models.a]
    else:
        ops, samples = [RuleOperators(world.rc, const_y)], 1
    if scenario is not None:
        ops = [ScenarioOperators(o, scenario, index) for o in ops]
        sampled = prepare or (lambda s: s)
        prepare = lambda s: delay_open_orders(sampled(s), scenario, index)
    return ensemble_rollout(start, policy, exo, ops, samples, world.rc, horizon, prepare)


def input_fidelity(base, scen_world, scenario, index, weeks) -> dict[str, float]:
    """Max |apply_scenario(base inputs) - scenario world's inputs| on the edited fields, event weeks."""
    out = {"demand": 0.0, "available_capacity": 0.0, "known_capacity": 0.0, "quoted_lt": 0.0}
    cr, cs = index.columns[RES]["available_capacity"], index.columns[SUP]["quoted_lt_wk"]
    for w in weeks:
        a, s = apply_scenario(base.exogenous(w), scenario, index), scen_world.exogenous(w)
        out["demand"] = max(out["demand"], float((a.demand - s.demand).abs().max()))
        out["available_capacity"] = max(out["available_capacity"],
                                        float((a.node_rows[RES][:, cr] - s.node_rows[RES][:, cr]).abs().max()))
        out["known_capacity"] = max(out["known_capacity"], float((a.known_capacity - s.known_capacity).abs().max()))
        out["quoted_lt"] = max(out["quoted_lt"], float((a.node_rows[SUP][:, cs] - s.node_rows[SUP][:, cs]).abs().max()))
    return out


def effect_rows(meta: dict, series: dict, actual_base: pd.DataFrame, actual_scen: pd.DataFrame | None,
                sets: dict, net, cells: tuple[set, set], weeks) -> list[dict]:
    """`series`: variant -> (scenario series, base series), each quantity [H, P, N]."""
    rows = []
    ab = actual_base.set_index(["week", "sku"])
    as_ = actual_scen.set_index(["week", "sku"]) if actual_scen is not None else None
    for variant, (sv, bv) in series.items():
        for q, which in QUANTITIES.items():
            eff = sv[q] - bv[q]                                       # [H, P, N] paired
            qs = torch.quantile(eff, torch.tensor([0.1, 0.5, 0.9], dtype=eff.dtype), dim=1)
            mean = eff.mean(1)
            for h, w in enumerate(weeks):
                for i in sets[which]:
                    sku = net.skus[i]
                    base_a = float(ab.loc[(w, sku), q])
                    gen = float(as_.loc[(w, sku), q]) - base_a if (variant == "a" and as_ is not None) else np.nan
                    rows.append({**meta, "variant": variant, "h": h + 1, "quantity": q, "sku": sku,
                                 "primary": (q, sku) in cells[0], "check": (q, sku) in cells[1], "base_actual": base_a,
                                 "gen_effect": gen, "mean": float(mean[h, i]), "p10": float(qs[0, h, i]),
                                 "p50": float(qs[1, h, i]), "p90": float(qs[2, h, i])})
    return rows


def run_seed(seed: int, args, models: Models, cfg, calib, schema, patience, plan_only=False) -> tuple[list, list]:
    name = f"seed_{seed}"
    base = HistoryWorld.load(ROOT, name, schema, patience, args.data_root)
    calendar = seed_calendar(cfg, seed)
    plan = []
    for kind in args.scenarios:
        busy = busy_weeks(kind, calendar, ROOT / args.data_root / name)
        plan += [(kind, t0) for t0 in pick_starts(busy, args.per_seed, args.horizon)]
    if plan_only:
        return [], [{"dataset": name, "scenario": k, "start": t0} for k, t0 in plan]
    index = ScenarioIndex.from_world(base)
    const_y = base.constant_yield(TRAIN_LAST)
    base_inputs = WorldInputs.build(base.rc, operator_context(base.rc), base.ds, base.tensors, schema, *models.scalers)
    net = base.net
    sets = {"all": list(range(net.n)), "finished": net.finished_index.tolist(),
            "made": [i for i in range(net.n) if bool(net.is_make[i])],
            "supplied": [i for i in range(net.n) if not bool(net.is_finished[i])]}
    rows, runs = [], []
    for kind, t0 in plan:
        t = time.time()
        scenario = Scenario(kind, t0, SCENARIOS[kind][0](t0))
        index.check_targets(scenario)
        data_dir = f"{args.scenario_root}/{kind}_t{t0}"
        build_scenario_dataset(ROOT, data_dir, cfg, calib, schema, seed, scenario)
        sw = HistoryWorld.load(ROOT, name, schema, patience, data_dir)
        diffs = start_differences(base, sw, t0)
        weeks = list(range(t0 + 1, t0 + args.horizon + 1))
        fid = input_fidelity(base, sw, scenario, index, [w for w in weeks if w <= max(e.week_end for e in scenario.events)])
        runs.append({"dataset": name, "scenario": kind, "start": t0, "start_differences": diffs,
                     "input_fidelity": fid, "describe": scenario.describe()})
        if diffs:
            print(f"  WARNING {name} {kind} t0={t0}: history differs before the start: {diffs}", flush=True)
        s_inputs = WorldInputs.build(sw.rc, operator_context(sw.rc), sw.ds, sw.tensors, schema, *models.scalers)
        exo_b = {w: base.exogenous(w) for w in weeks}
        exo_a = {w: sw.exogenous(w) for w in weeks}
        exo_f = {w: apply_scenario(exo_b[w], scenario, index) for w in weeks}
        pol_b, pol_a = base.schedule(weeks), sw.schedule(weeks)
        start_b, start_a = base.state_at(t0, known_only=True), sw.state_at(t0, known_only=True)
        hb, hs = history_frame(base, weeks), history_frame(sw, weeks)
        cells = primary_cells(kind, base)
        for mode in args.modes:
            key = f"{name}|{kind}|{t0}|{mode}"
            go = lambda world, inputs, start, pol, exo, sc, mode=mode, key=key: run_mode(
                mode, models, world, inputs, start, pol, exo, sc, index, const_y, key, args.samples, args.horizon)
            sb = go(base, base_inputs, start_b, pol_b, exo_b, None)
            series = {"a": (go(sw, s_inputs, start_a, pol_a, exo_a, scenario), sb),
                      "b": (go(base, base_inputs, start_b, pol_b, exo_f, scenario), sb)}
            meta = {"dataset": name, "scenario": kind, "start": t0, "mode": mode}
            rows += effect_rows(meta, series, hb, hs, sets, net, cells, weeks)
        print(f"  {name} {kind} t0={t0}: {time.time() - t:.0f}s", flush=True)
    return rows, runs


def print_report(rep: dict, acc: dict) -> None:
    for scen, by_mode in rep.items():
        print(f"\n{scen}  (accepted: {acc.get(scen)})")
        for mode, r in by_mode.items():
            p, a, tot = r["primary"], r["all"], r["primary_total"]
            fmt = lambda v: "-" if v is None else f"{v:.2f}"
            print(f"  {mode:6s} primary: dir {fmt(p['direction'])} band {fmt(p['band'])} size {fmt(p['size'])} "
                  f"slope {fmt(p['slope'])} peak±1 {fmt(p.get('peak_within_1wk'))} ({p['cells']} cells) | "
                  f"all: dir {fmt(a['direction'])} band {fmt(a['band'])} ({a['cells']} cells) | total gen "
                  f"{tot['generator']:.0f} model(a) {tot['model_a']:.0f} frozen(b) {tot['model_b_frozen_plan']:.0f}")
            per = r.get("primary_per_quantity", {})
            if len(per) > 1:
                print("         " + " | ".join(f"{q} dir {fmt(v['direction'])} band {fmt(v['band'])} size "
                                             f"{fmt(v['size'])} ({v['cells']})" for q, v in per.items()))
            if "check" in r:
                c = r["check"]
                print(f"         check (given receipts): size {fmt(c['size'])} gen {c['generator']:.0f} "
                      f"model {c['model_a']:.0f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="*", type=int, default=[3, 4, 5, 6, 7])
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--per-seed", type=int, default=3, help="start weeks per seed and scenario")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--modes", nargs="*", default=["world", "A", "rule"], choices=["world", "A", "rule"])
    ap.add_argument("--data-root", default="data_large")
    ap.add_argument("--scenario-root", default="data_scenarios")
    ap.add_argument("--gen-config", default="config/data_gen_large.yaml")
    ap.add_argument("--calibration", default="config/shakti_calibration.yaml")
    ap.add_argument("--world", default=str(ROOT / "artifacts" / "outlook_6g_pretrain"))
    ap.add_argument("--world-variant", default="snapshot_full")
    ap.add_argument("--models", default=str(ROOT / "artifacts" / "operators_6f_v31"))
    ap.add_argument("--a-variant", default="features-only")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "whatif_6f7"))
    ap.add_argument("--plan-only", action="store_true", help="only print the chosen start weeks")
    args = ap.parse_args(argv)
    if any(s <= 2 for s in args.seeds):
        print("ERROR: seeds 0-2 are training seeds; what-ifs are scored on held-out seeds only", file=sys.stderr)
        return 1
    cfg = load_generator_config(ROOT / args.gen_config)
    calib = load_calibration(ROOT / args.calibration, cfg.demand.growth_bounds, cfg.demand.residual_damping)
    schema = load_schema(ROOT / "config" / "network.yaml")
    patience = customer_patience(ROOT / args.gen_config)
    models = None if args.plan_only else Models(args)
    rows, runs = [], []
    for seed in args.seeds:
        t = time.time()
        r, ru = run_seed(seed, args, models, cfg, calib, schema, patience, args.plan_only)
        rows += r
        runs += ru
        print(f"seed_{seed}: {time.time() - t:.0f}s", flush=True)
    if args.plan_only:
        print(pd.DataFrame(runs).to_string(index=False))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out / "whatif_rows.parquet", index=False)
    rep = scenario_report(df)
    acc = accepted(rep, "world", extra={"s4_delay": {"min_band": 0.7, "check_size": (0.95, 1.05)}})
    payload = {"seeds": args.seeds, "horizon": args.horizon, "samples": args.samples, "modes": args.modes,
               "runs": runs, "accepted_world": acc, "metrics": rep}
    (out / "whatif_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_report(rep, acc)
    print(f"\nWrote {out / 'whatif_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
