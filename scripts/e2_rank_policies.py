"""E1/E2: run every policy from every start week on the generator (truth) and on each world model.

    python scripts/e2_rank_policies.py                                  # full E2 (config/policy_eval.yaml)
    python scripts/e2_rank_policies.py --datasets seed_3 --starts 100 --policies P00 P35 \
        --models hgwm fixed_rule --conditions normal --paths 20 --out artifacts/e1_check     # E1 check

For each dataset: one logged generator run keeps the state at each start week (hgwm.datagen.policy_run).
For each start week, condition and policy:
  generator   13 policy weeks from the saved true state (paired draws: same for every policy)
  models      13 closed-loop weeks from the actual state at the start: each week the same policy
              rules decide from the model's predicted state (hgwm.policy.planner)
Writes (per dataset, appended):
  costs.csv           one row per (dataset, start, condition, policy, model, path): J and its parts, plus
                      purchase_spend, end_stock_value, end_open_order_value (not in J; for rescoring)
  generator_records.parquet   the generator's item-weeks (decision features for the distance measure)
  run_manifest.json   settings, model files' hash, timings
"""
from __future__ import annotations

import argparse
import hashlib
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

from hgwm.datagen.calibration import load_calibration  # noqa: E402
from hgwm.datagen.config import load_generator_config  # noqa: E402
from hgwm.datagen.policy_run import base_run, run_policy, seed_context, with_tender  # noqa: E402
from hgwm.encoder.normalize import FeatureScaler  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.operators.conditions import ConditionScaler  # noqa: E402
from hgwm.operators.lateness import LATENESS_FILE, Lateness  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402
from hgwm.policy.closed_loop import model_policy_run, tendered  # noqa: E402
from hgwm.policy.cost import CostConfig, item_prices, total_cost  # noqa: E402
from hgwm.policy.policies import load_policies  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience  # noqa: E402
from hgwm.transition.lateness_start import LatenessStart  # noqa: E402
from hgwm.transition.open_order_odds import OpenOrderOdds, load_odds, sample_open_orders_operator  # noqa: E402
from hgwm.transition.residuals import RESIDUALS_FILE, ResidualPools, sample_open_orders  # noqa: E402
from hgwm.transition.week_operators import ModelOperators, RuleOperators, operator_context  # noqa: E402
from hgwm.transition.world_inputs import WorldInputs  # noqa: E402
from hgwm.transition.world_operators import WorldOperators  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "policy_eval.yaml"


def start_weeks(cfg: dict, datasets: list[str]) -> dict[str, list[int]]:
    s = cfg["start_weeks"]
    out = {}
    for d, name in enumerate(datasets):
        weeks = [s["first"] + s["shift"] * d + s["step"] * j for j in range(s["per_dataset"])]
        if max(weeks) > s["last_allowed"]:
            raise ValueError(f"{name}: start week {max(weeks)} > {s['last_allowed']} (test weeks must stay untouched)")
        out[name] = weeks
    return out


def files_hash(dirs: list[Path]) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for f in sorted(p for p in Path(d).rglob("*") if p.is_file()):
            h.update(f.relative_to(d).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:12]


# --------------------------------------------------------------------------- model set-up

class ModelSet:
    """One model's operator factory for one dataset."""

    def __init__(self, name: str, spec: dict, world: HistoryWorld, schema, const_y, copies: int):
        self.name, self.kind, self.world = name, spec["kind"], world
        self.prepare, self.version, self.trained = None, "fixed", 0
        rc = world.rc
        if self.kind == "rule":
            self.members, self.make = 1, (lambda m, gen: RuleOperators(rc, const_y))
            return
        root = ROOT / spec["dir"]
        dirs = sorted((root / "mlp" / spec["variant"]).glob("member_*"))
        if not dirs:
            raise FileNotFoundError(f"{name}: no trained members under {root / 'mlp' / spec['variant']}")
        self.trained, self.members, self.version = len(dirs), copies, files_hash(dirs)
        models = [load_operator_model(d)[0] for d in dirs]
        if self.kind == "world":
            scalers = (FeatureScaler.load(root / "scaler_world.json"),
                       ConditionScaler.load(root / "condition_scaler.json"))
            inputs = WorldInputs.build(rc, operator_context(rc), world.ds, world.tensors, schema, *scalers)
            noise = ResidualPools.load(root / "mlp" / spec["variant"] / RESIDUALS_FILE) if spec.get("noise") else None
            self.make = lambda m, gen: WorldOperators(models[m % len(models)], inputs, rc, const_y, gen, noise=noise)
            self._add_lateness(spec, root / "mlp" / spec["variant"])
            if spec.get("open_orders") == "operator":
                self._operator_open_orders(root / "mlp" / spec["variant"], world, rc, noise)
            elif noise is not None and noise.open_orders is not None:
                sup_of = torch.where(rc.po_rows, rc.supplier_matrix.argmax(-1), torch.tensor(-1))
                self.prepare = lambda s, gen, m=0: sample_open_orders(s, noise.open_orders, sup_of, gen)
        elif self.kind == "operators":
            scaler = FeatureScaler.load(root / "scaler.json") if (root / "scaler.json").exists() else None
            edges = {k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in world.tensors.edge_index.items()}
            ly = bool(spec.get("learned_yield", False))
            self.make = lambda m, gen: ModelOperators(models[m % len(models)], scaler, rc, const_y, edges, gen,
                                                      learned_yield=ly)
            self._add_lateness(spec, root / "mlp" / spec["variant"])
            if spec.get("open_orders") == "operator":
                self._operator_open_orders(root / "mlp" / spec["variant"], world, rc, None)
        else:
            raise ValueError(f"{name}: unknown model kind {self.kind!r}")

    def _add_lateness(self, spec: dict, variant_dir: Path) -> None:
        """Late in-house lots and linked supplier delays (`lateness: true`, or a Lateness object)."""
        given = spec.get("lateness")
        self.lateness = Lateness.load(variant_dir / LATENESS_FILE) if given is True else (given or None)
        if self.lateness is None:
            return
        if spec.get("open_orders") != "operator":
            raise ValueError(f"{self.name}: lateness needs open_orders: operator")
        make, lateness = self.make, self.lateness
        self.make = lambda m, gen: make(m, gen).with_lateness(lateness, m)

    def _operator_open_orders(self, variant_dir: Path, world: HistoryWorld, rc, noise) -> None:
        """Open orders at the start get their arrival from the delay operator (copy m's odds)."""
        table, dataset = load_odds(variant_dir), world.ds.root.name
        odds = [OpenOrderOdds.from_table(table, list(rc.net.skus), dataset, k) for k in range(self.trained)]
        fill_noise = (lambda f, gen: noise.sample("fill", f, gen)) if noise is not None else None
        if self.lateness is not None:
            begin = LatenessStart(world, self.lateness)
            self.prepare = lambda s, gen, m=0: begin.prepare(s, odds[m % len(odds)], gen, fill_noise, m)
            return
        self.prepare = lambda s, gen, m=0: sample_open_orders_operator(s, odds[m % len(odds)], rc.po_rows, gen,
                                                                       fill_noise, world.expedited_by(s.week))

    def paths(self, requested: int) -> int:
        return 1 if self.kind == "rule" else requested


# --------------------------------------------------------------------------- one dataset

def run_dataset(name: str, starts: list[int], args, cfg: dict, gen_cfg, calib, policies: dict, schema,
                patience, prices, cc: CostConfig) -> tuple[list[dict], list[dict], dict]:
    H = cfg["horizon_weeks"]
    seed = int(name.split("_")[1])
    t = time.perf_counter()
    ctx = seed_context(gen_cfg, calib, seed)
    base = base_run(ctx, starts, last_week=max(starts) + H)
    world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
    const_y = world.constant_yield(cfg["train_last_week"])
    models = {m: ModelSet(m, cfg["models"][m], world, schema, const_y, args.copies) for m in args.models}
    timing = {"setup_s": round(time.perf_counter() - t, 1), "generator_s": 0.0}
    timing.update({f"{m}_s": 0.0 for m in models})
    cost_rows, gen_records = [], []
    for t0 in starts:
        start = world.state_at(t0, known_only=True)
        for cond in args.conditions:
            spec = cfg["conditions"][cond]
            gctx, exo = ctx, {w: world.exogenous(w) for w in range(t0 + 1, t0 + H + 1)}
            if spec:
                skus = gen_cfg.groups[spec["group"]]
                gctx = with_tender(ctx, t0, skus, spec["uplift"], spec["first_week"], spec["last_week"])
                tender_weeks = range(t0 + spec["first_week"], t0 + spec["last_week"] + 1)
                exo = {w: tendered(e, world.rc, skus, spec["uplift"]) if w in tender_weeks else e
                       for w, e in exo.items()}
            tag = {"dataset": name, "start": t0, "condition": cond}
            for pid in args.policies:
                rule = policies[pid]
                t1 = time.perf_counter()
                rows, ot_rows = run_policy(gctx, base.snapshots[t0], t0, H, rule, base)
                ot = pd.DataFrame(ot_rows)          # logged S&OP overtime: the same for both sides
                timing["generator_s"] += time.perf_counter() - t1
                rec = pd.DataFrame(rows).assign(path=0)
                gen_records += [{**tag, "policy": pid, **r} for r in rows]
                cost_rows += _costs(rec, prices, cc, {**tag, "policy": pid, "model": "generator",
                                                      "model_version": "generator"}, ot)
                pctx = replace(gctx, policy=replace(rule, anchor_week=t0 + 1))
                for m, ms in models.items():
                    t1 = time.perf_counter()
                    rows = model_policy_run(start, ms.make, ms.members, ms.paths(args.paths), pctx, base,
                                            base.snapshots[t0], exo, world.rc, H, name, cfg["allocation_mode"],
                                            ms.prepare, plan_columns=ms.kind == "world",
                                            draws=cfg.get("draws", "shared"))
                    timing[f"{m}_s"] += time.perf_counter() - t1
                    cost_rows += _costs(pd.DataFrame(rows), prices, cc, {**tag, "policy": pid, "model": m,
                                                                          "model_version": ms.version}, ot)
            print(f"    {name} start {t0} {cond}: done ({time.perf_counter() - t:.0f}s so far)", flush=True)
    info = {m: {"version": ms.version, "trained_members": ms.trained, "members_used": ms.members}
            for m, ms in models.items()}
    return cost_rows, gen_records, {"timing": {k: round(v, 1) for k, v in timing.items()}, "models": info}


def _costs(records: pd.DataFrame, prices, cc: CostConfig, tag: dict, overtime: pd.DataFrame) -> list[dict]:
    per_path = total_cost(records, prices, cc, by=("path",), overtime=overtime, end_values=True)
    return [{**tag, **r} for r in per_path.to_dict("records")]


# --------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--starts", nargs="*", type=int, help="start weeks (default: from the config)")
    ap.add_argument("--policies", nargs="*", help="policy ids (default: all)")
    ap.add_argument("--models", nargs="*", help="model names from the config (default: all)")
    ap.add_argument("--conditions", nargs="*", help="default: all")
    ap.add_argument("--copies", type=int)
    ap.add_argument("--paths", type=int)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "e2_ranking"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pol_path = ROOT / cfg["policies"]
    if not pol_path.exists():
        pol_path = ROOT / "Vizuara" / cfg["policies"]
    policies = load_policies(pol_path)
    args.policies = args.policies or list(policies)
    unknown = [p for p in args.policies if p not in policies]
    args.models = args.models or list(cfg["models"])
    args.conditions = args.conditions or list(cfg["conditions"])
    bad = ([f"policy {p}" for p in unknown] + [f"model {m}" for m in args.models if m not in cfg["models"]]
           + [f"condition {c}" for c in args.conditions if c not in cfg["conditions"]])
    if bad:
        print(f"ERROR: unknown {', '.join(bad)}", file=sys.stderr)
        return 1
    args.copies = args.copies or cfg["copies"]
    args.paths = args.paths or cfg["paths_per_copy"]
    datasets = args.datasets or cfg["datasets"]
    starts = start_weeks(cfg, cfg["datasets"])
    if args.starts:
        H, last = cfg["horizon_weeks"], cfg["start_weeks"]["last_allowed"]
        if min(args.starts) < cfg["start_weeks"]["first"] or max(args.starts) > last:
            print(f"ERROR: start weeks must be in {cfg['start_weeks']['first']}..{last} "
                  f"(test weeks from {last + H + 1} untouched)", file=sys.stderr)
            return 1
        starts = {d: list(args.starts) for d in datasets}
    gen_cfg = load_generator_config(ROOT / cfg["generator_config"])
    calib = load_calibration(ROOT / cfg["calibration"], gen_cfg.demand.growth_bounds, gen_cfg.demand.residual_damping)
    schema = load_schema(ROOT / "config" / "network.yaml")
    patience = customer_patience(ROOT / cfg["generator_config"])
    prices = item_prices(gen_cfg)
    cc = CostConfig(gen_cfg.inventory.holding_rate_per_year, cfg["cost"]["backlog_rate_per_week"],
                    cfg["cost"]["lost_sale_rate"], gen_cfg.sop.overtime.cost_per_unit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"config": cfg, "policies_file": str(pol_path.relative_to(ROOT)), "policies": args.policies,
                "models": args.models, "conditions": args.conditions, "copies": args.copies,
                "paths_per_copy": args.paths, "starts": starts, "datasets": {}}
    costs_path, rec_path = out / "costs.csv", out / "generator_records.parquet"
    all_costs, all_records = [], []
    for name in datasets:
        t = time.perf_counter()
        costs, records, info = run_dataset(name, starts[name], args, cfg, gen_cfg, calib, policies, schema,
                                           patience, prices, cc)
        all_costs += costs
        all_records += records
        pd.DataFrame(all_costs).to_csv(costs_path, index=False)
        pd.DataFrame(all_records).to_parquet(rec_path, index=False)
        manifest["datasets"][name] = {**info, "seconds": round(time.perf_counter() - t, 1)}
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        print(f"  {name}: {time.perf_counter() - t:.0f}s -> {costs_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
