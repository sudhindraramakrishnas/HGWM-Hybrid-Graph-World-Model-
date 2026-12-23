"""Phase 6F: train the world encoder and compare it with the hand-made-input model and the floor.

    python scripts/world_encoder.py                                   # data_large, 3 copies each
    python scripts/world_encoder.py --members 5 --variants world      # final comparison copies
    python scripts/world_encoder.py --quick                           # 3 epochs, 1 copy (smoke run)

Training rule (user, 2026-11-22): fit on seeds 0-2 only (15 years: weeks 2-182 train, 183-221 stop
early). Seeds 3-7 are scored on weeks 2-221 and never trained on; test weeks 222-260 untouched.
Variants (all with rationed rows x3 / late orders x2 in the loss, 6F D2):
  world               stages 1-3 (hgwm.encoder.world): rich state + history, conditions of the week,
                      a fixed rationing-arithmetic layer in stage 2 (option 1); operators read h +
                      that arithmetic + own action / exogenous
  features-only       model A: hand-made inputs (proportional share, material cover, ...), z = 0
  spec-features-only  the floor: action / exogenous only, z = 0
Writes <out>/mlp/<variant>/member_k, scalers, operator tables and report_6f.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_operators import BASELINES, summarise  # noqa: E402
from encoder_value import DR_MEASURES, HOLDOUT, mark_holdout, shock_filter  # noqa: E402
from fit_operators import _spec, build_tables  # noqa: E402

from hgwm.data.feature_roles import GLOBAL  # noqa: E402
from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.encoder.config import load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.gnn import parameter_count  # noqa: E402
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.encoder.rich_state import with_rich_state  # noqa: E402
from hgwm.encoder.world import WorldConfig, build_world_model  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.operators.conditions import (  # noqa: E402
    COND_COLUMNS,
    ConditionScaler,
    attach_world,
    build_conditions,
    physics_bank,
)
from hgwm.operators.evaluate import average_predictions, unit_metrics  # noqa: E402
from hgwm.operators.model import META_FILE, build_operator_model, load_operator_model, save_operator_model  # noqa: E402
from hgwm.operators.train import TrainingData, evaluate, predict, train_operator_model  # noqa: E402

WORLD, A, FLOOR = "world", "features-only", "spec-features-only"
WORLD_EPOCHS, WORLD_PATIENCE = 300, 50


def world_inputs(names, tensors, data_root: Path, train_names, splits, mcfg, out: Path):
    """Rich tensors, their scaler, the week conditions and the world graph bank."""
    schema = load_schema(ROOT / "config" / "network.yaml")
    rich, arrays = {}, {}
    for n in names:
        ds = load_dataset(data_root / n)
        rich[n] = with_rich_state(tensors[n], ds, schema)
        arrays[n] = build_conditions(ds, rich[n], schema)
    weeks = state_weeks_for_split(splits, "train")
    scaler = fit_scaler(rich[train_names[0]], weeks, mcfg.scaling, extra=[rich[n] for n in train_names[1:]])
    scaler.save(out / "scaler_world.json")
    fit_rows = [(np.asarray(rich[n].weeks) >= weeks[0]) & (np.asarray(rich[n].weeks) <= weeks[1]) for n in train_names]
    cscaler = ConditionScaler.fit([arrays[n] for n in train_names], fit_rows)
    cscaler.save(out / "condition_scaler.json")
    bank = attach_world(build_graph_bank(rich, scaler), arrays, cscaler,
                        lambda x: scaler.transform(GLOBAL, x), tensors[names[0]].edge_attr)
    return rich, bank


def world_spec(rich, wcfg: WorldConfig) -> dict:
    first = next(iter(rich.values()))
    return {"kind": "world", "in_dims": {t: len(n) for t, n in first.feature_names.items()},
            "n_nodes": {t: len(n) for t, n in first.node_ids.items()},
            "edge_types": [list(e) for e in first.edge_index], "global_dim": len(first.global_feature_names),
            "cond_dims": {t: len(c) for t, c in COND_COLUMNS.items()}, "world": wcfg.to_dict()}


def train_member(variant, spec, data, tcfg, seed, out: Path, reuse: bool, curves: bool = False):
    if reuse and (out / META_FILE).exists():
        model, meta = load_operator_model(out)
        return model, meta["best_epoch"], meta.get("seconds"), "loaded"
    if spec.get("kind") == "world":
        model = build_world_model(spec["in_dims"], spec["n_nodes"], [tuple(e) for e in spec["edge_types"]],
                                  spec["global_dim"], spec["cond_dims"], WorldConfig(**spec["world"]))
    else:
        model = build_operator_model(spec["in_dims"], [tuple(e) for e in spec["edge_types"]], spec["global_dim"],
                                     None, tcfg.hidden, tcfg.dropout, spec["feature_set"], False)
    res = train_operator_model(model, data, tcfg, seed=seed, track_train=curves)
    save_operator_model(res.model, out, {**spec, "variant": variant, "seed": seed, "best_epoch": res.best_epoch,
                                         "seconds": round(res.seconds)})
    (out / "history.json").write_text(json.dumps(res.history, indent=1), encoding="utf-8")
    return res.model, res.best_epoch, round(res.seconds), "trained"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data_large")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "operators_6f"))
    ap.add_argument("--train-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="*", default=[WORLD, A, FLOOR])
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--rebuild-tables", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="load saved members instead of retraining")
    ap.add_argument("--curves", action="store_true", help="also score the train split each epoch (history.json)")
    ap.add_argument("--quick", action="store_true", help="3 epochs, 1 copy (smoke run)")
    ap.add_argument("--world", nargs="*", default=[], help="WorldConfig overrides, e.g. node_identity=false latent_dropout=0.5")
    args = ap.parse_args(argv)
    data_root, out = ROOT / args.data_root, Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted((p.name for p in data_root.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    train_names = [f"seed_{k}" for k in args.train_seeds]
    held = [n for n in names if n not in train_names]
    if len(train_names) > 3:
        raise SystemExit("training-data rule: at most 3 seeds (15 years)")
    mcfg = load_model_config(ROOT / "config" / "model.yaml")
    tcfg = mcfg.operators.model_copy(update={"max_epochs": 3}) if args.quick else mcfg.operators
    members = 1 if args.quick else args.members
    splits = load_split_config(ROOT / "config" / "splits.yaml")

    tables, tensors, net = build_tables(names, out, args.rebuild_tables, data_root=data_root)
    tables = mark_holdout(tables, set(held))
    base_scaler = fit_scaler(tensors[train_names[0]], state_weeks_for_split(splits, "train"), mcfg.scaling,
                             extra=[tensors[n] for n in train_names[1:]])
    data = {"base": TrainingData.build(tables, build_graph_bank(tensors, base_scaler), net, emphasis=True)}
    specs = {A: {**_spec(tensors[names[0]], None, tcfg.hidden, tcfg.dropout), "feature_set": "full"},
             FLOOR: {**_spec(tensors[names[0]], None, tcfg.hidden, tcfg.dropout), "feature_set": "spec"}}
    if WORLD in args.variants:
        rich, wbank = world_inputs(names, tensors, data_root, train_names, splits, mcfg, out)
        wbank = physics_bank(tables.allocation, wbank, net)          # option 1: fixed rationing arithmetic
        data["world"] = TrainingData.build(tables, wbank, net, emphasis=True)
        over = {k: _value(v) for k, v in (s.split("=", 1) for s in args.world)}
        specs[WORLD] = world_spec(rich, WorldConfig(head_hidden=tcfg.hidden, head_dropout=tcfg.dropout, **over))
    # the world model learns rationing slowly (the arithmetic forms first): longer training (6F diagnosis)
    wcfg_train = tcfg if args.quick else tcfg.model_copy(update={"max_epochs": WORLD_EPOCHS, "patience": WORLD_PATIENCE})
    print(f"Training {train_names} | scoring {held} | rows: " + ", ".join(
        f"{k} train {len(r.index('train'))} / scored {len(r.index(HOLDOUT))}" for k, r in data["base"].rows.items()),
        flush=True)

    slices = {"held-out seeds": (HOLDOUT, {}),
              "held-out, disruption weeks": (HOLDOUT, {"row_filter": shock_filter(held, data_root)}),
              "training seeds, validation weeks": ("validation", {})}
    report = {"data_root": args.data_root, "training": train_names, "held_out": held, "members": members,
              "results": {}, "baselines": {}, "training_runs": {}}
    for v in args.variants:
        d = data["world" if v == WORLD else "base"]
        preds = {s: [] for s in {sp for sp, _ in slices.values()}}
        for k in range(members):
            model, best, secs, how = train_member(v, specs[v], d, wcfg_train if v == WORLD else tcfg, k,
                                                  out / "mlp" / v / f"member_{k}", args.reuse, args.curves)
            val = evaluate(model, d, "validation")
            weights = parameter_count(model) if v == WORLD else 0
            print(f"  {v} member {k} ({how}): best epoch {best}, {secs}s, weights {weights}, validation "
                  + ", ".join(f"{a} {b:.3f}" for a, b in val.items()), flush=True)
            report["training_runs"].setdefault(v, []).append({"member": k, "best_epoch": best, "seconds": secs,
                                                              "weights": weights, "validation": val})
            for s in preds:
                preds[s].append(predict(model, d, s))
        for sl, (split, kw) in slices.items():
            per = [unit_metrics(d, p, **kw) for p in preds[split]]
            ens = unit_metrics(d, average_predictions(preds[split]), **kw)
            report["results"].setdefault(sl, {})[v] = summarise(per, ens)
            report["baselines"].setdefault(sl, {label: float(ens[op][key]) for label, (op, key) in BASELINES.items()})
    report["gains_held_out"] = gains(report["results"].get("held-out seeds", {}))
    (out / "report_6f.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for sl, res in report["results"].items():
        print(f"\n== {sl}  (baselines: " + ", ".join(f"{k} {x:.3f}" for k, x in report["baselines"][sl].items()) + ")")
        for v, m in res.items():
            print(f"  {v:20s} " + " | ".join(f"{label.split(' (')[0]} {x['ensemble']:.3f} ({x['mean']:.3f}±{x['std']:.3f})"
                                             for label, x in m.items() if isinstance(x, dict) and "ensemble" in x))
    print("\nGains of the world encoder (held out): " + json.dumps(report["gains_held_out"], indent=1))
    print(f"Wrote {out / 'report_6f.json'}")
    return 0


def _value(text: str):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def gains(results: dict) -> dict:
    out = {}
    if WORLD not in results:
        return out
    for other in (A, FLOOR):
        if other not in results:
            continue
        for label in results[WORLD]:
            w, o = results[WORLD][label], results[other][label]
            if isinstance(w, dict) and "ensemble" in w and o.get("ensemble"):
                out.setdefault(f"world vs {other}", {})[label] = {
                    "world": w["ensemble"], "other": o["ensemble"],
                    "gain": (o["ensemble"] - w["ensemble"]) / o["ensemble"] if "auc" not in label.lower()
                    else (w["ensemble"] - o["ensemble"]) / o["ensemble"]}
    out["dr_measures"] = DR_MEASURES
    return out


if __name__ == "__main__":
    raise SystemExit(main())
