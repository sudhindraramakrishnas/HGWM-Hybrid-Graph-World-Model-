"""Phase 5R sanity fit: encoder + MLP operator heads trained jointly, scored on validation.

    python scripts/fit_operators.py                        # all data/seed_* -> artifacts/operators/
    python scripts/fit_operators.py --variants compact-32  # one encoder variant only
    python scripts/fit_operators.py --quick                # few epochs (smoke run)
    python scripts/fit_operators.py --reuse                # load models already trained, train the rest

Variants: full-32, compact-32, full-16, compact-16 (encoder sizes) and features-only
(no encoder, z = 0: what the trained encoder adds). The best variant on validation loss
is trained as a 5-member ensemble (different seeds), and its spread is reported.
Errors are in real units on validation weeks 183-221, against the same fixed baselines as
Phase 5; the 5-seed tree results stay in report_trees_reference.json for reference.

This is a report, not a gate: rollout training is Phase 7, gates are Phase 11.
Writes artifacts/operators/: tables (parquet), scaler.json, mlp/<variant>/member_<k>/
(model.pt + model.json), report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.data.triples import load_triples  # noqa: E402
from hgwm.encoder.config import EncoderConfig, compact, load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.gnn import parameter_count  # noqa: E402
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.graph.build_graph import build_static_graph  # noqa: E402
from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.graph.snapshots import load_graph_tensors  # noqa: E402
from hgwm.operators.evaluate import average_predictions, ensemble_spread, unit_metrics  # noqa: E402
from hgwm.operators.features import OperatorContext  # noqa: E402
from hgwm.operators.history import OperatorTables, operator_tables, stack_tables  # noqa: E402
from hgwm.operators.known import KnownTables  # noqa: E402
from hgwm.operators.model import (  # noqa: E402
    META_FILE,
    build_operator_model,
    load_operator_model,
    save_operator_model,
)
from hgwm.operators.train import TrainingData, evaluate, predict, train_operator_model  # noqa: E402
from hgwm.transition.network import build_wm_network  # noqa: E402

TABLES = ("allocation", "production", "yield_", "lead_time")
FIRST_FIVE = {f"seed_{i}" for i in range(5)}


def variants(base: EncoderConfig, dropout: float) -> dict[str, EncoderConfig | None]:
    b32 = base.model_copy(update={"dropout": dropout})
    b16 = b32.model_copy(update={"hidden_dim": 16, "latent_dim": 16})
    return {"full-32": b32, "compact-32": compact(b32), "full-16": b16, "compact-16": compact(b16),
            "features-only": None}


def artifact_dir(kind: str, data_root: Path, name: str) -> Path:
    """artifacts/<kind>/<name> for data/, artifacts/<data folder>/<kind>/<name> for any other one."""
    if Path(data_root).name == "data":
        return ROOT / "artifacts" / kind / name
    return ROOT / "artifacts" / Path(data_root).name / kind / name


def build_tables(names: list[str], cache: Path, rebuild: bool,
                 data_root: Path = ROOT / "data") -> tuple[OperatorTables, dict, object]:
    schema = load_schema(ROOT / "config" / "network.yaml")
    splits = load_split_config(ROOT / "config" / "splits.yaml")
    tensors, per, net = {}, {}, None
    cached = not rebuild and all((cache / f"table_{t.rstrip('_')}.parquet").exists() for t in TABLES)
    if cached:
        stacked = OperatorTables(*(pd.read_parquet(cache / f"table_{t.rstrip('_')}.parquet") for t in TABLES))
        cached = set(stacked.allocation["dataset"]) == set(names) if "dataset" in stacked.allocation else False
    for name in names:
        tensors[name] = load_graph_tensors(artifact_dir("graph", data_root, name))
        if net is None or not cached:
            ds = load_dataset(Path(data_root) / name)
            graph = build_static_graph(ds, schema)
            net = build_wm_network(graph)
        if not cached:
            ctx = OperatorContext.build(net, ds.table("mdm_skus").set_index("sku")["unit_cost"].to_dict())
            per[name] = operator_tables(tensors[name], load_triples(artifact_dir("triples", data_root, name)),
                                        ctx, schema, KnownTables.from_dataset(ds), splits)
            print(f"  tables: {name}")
    if not cached:
        stacked = stack_tables(per)
        cache.mkdir(parents=True, exist_ok=True)
        for t in TABLES:
            getattr(stacked, t).to_parquet(cache / f"table_{t.rstrip('_')}.parquet", index=False)
    return stacked, tensors, net


def _spec(tensors, enc: EncoderConfig | None, hidden: int, dropout: float) -> dict:
    return {"in_dims": {t: len(n) for t, n in tensors.feature_names.items()},
            "edge_types": [list(e) for e in tensors.edge_index], "global_dim": len(tensors.global_feature_names),
            "encoder": enc.model_dump() if enc is not None else None, "hidden": hidden, "dropout": dropout}


def run_variant(name, enc, spec, data, tcfg, seed, out: Path, reuse: bool = False):
    """Train one model (or, with `reuse`, load the one already saved in `out`) and score it."""
    if reuse and (out / META_FILE).exists():
        model, meta = load_operator_model(out)
        best_epoch, seconds, how = meta["best_epoch"], meta.get("seconds"), "loaded"
    else:
        model = build_operator_model(spec["in_dims"], [tuple(e) for e in spec["edge_types"]], spec["global_dim"],
                                     enc, tcfg.hidden, tcfg.dropout, spec.get("feature_set", "full"),
                                     spec.get("context", False))
        res = train_operator_model(model, data, tcfg, seed=seed)
        model, best_epoch, seconds, how = res.model, res.best_epoch, round(res.seconds), "trained"
        save_operator_model(model, out, {**spec, "variant": name, "seed": seed, "best_epoch": best_epoch,
                                         "seconds": seconds})
    val = evaluate(model, data, "validation")
    weights = parameter_count(model.encoder) if model.encoder is not None else 0
    print(f"  {name} seed {seed} ({how}): best epoch {best_epoch}, {seconds}s, encoder weights {weights}, "
          f"validation (1.0 = baseline) " + ", ".join(f"{k} {v:.3f}" for k, v in val.items()), flush=True)
    return model, best_epoch, seconds, val, weights


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--variants", nargs="*", help="subset of the variants (default: all)")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "operators"))
    ap.add_argument("--rebuild-tables", action="store_true")
    ap.add_argument("--quick", action="store_true", help="3 epochs, 2 ensemble members (smoke run)")
    ap.add_argument("--reuse", action="store_true", help="load models already saved under mlp/ instead of retraining")
    args = ap.parse_args(argv)
    names = args.datasets or sorted((p.name for p in (ROOT / "data").glob("seed_*") if p.is_dir()),
                                    key=lambda n: int(n.split("_")[1]))
    out = Path(args.out)
    mcfg = load_model_config(ROOT / "config" / "model.yaml")
    tcfg = mcfg.operators.model_copy(update={"max_epochs": 3, "ensemble_members": 2}) if args.quick else mcfg.operators

    tables, tensors, net = build_tables(names, out, args.rebuild_tables)
    splits = load_split_config(ROOT / "config" / "splits.yaml")
    first = tensors[names[0]]
    scaler = fit_scaler(first, state_weeks_for_split(splits, "train"), mcfg.scaling,
                        extra=[tensors[n] for n in names[1:]])
    scaler.save(out / "scaler.json")
    data = TrainingData.build(tables, build_graph_bank(tensors, scaler), net)
    print(f"Datasets {len(names)} | train rows: " + ", ".join(
        f"{k} {len(r.index('train'))}" for k, r in data.rows.items()))

    all_variants = variants(mcfg.encoder, tcfg.dropout)
    chosen = {k: v for k, v in all_variants.items() if not args.variants or k in args.variants}
    report = {"datasets": names, "train_config": tcfg.model_dump(), "baseline_train_loss": data.baseline,
              "variants": {}}
    preds = {}
    for name, enc in chosen.items():
        spec = _spec(first, enc, tcfg.hidden, tcfg.dropout)
        model, best_epoch, seconds, val, weights = run_variant(name, enc, spec, data, tcfg, 0,
                                                               out / "mlp" / name / "member_0", args.reuse)
        preds[name] = [predict(model, data, "validation")]
        report["variants"][name] = {"encoder_weights": weights, "best_epoch": best_epoch,
                                    "seconds": seconds, "validation_relative_loss": val,
                                    "validation_units": unit_metrics(data, preds[name][0]),
                                    "validation_units_seeds_0_4": unit_metrics(data, preds[name][0], FIRST_FIVE)}

    encoders = [k for k in report["variants"] if k != "features-only"]
    if encoders:
        best = min(encoders, key=lambda k: report["variants"][k]["validation_relative_loss"]["total"])
        spec = _spec(first, chosen[best], tcfg.hidden, tcfg.dropout)
        for seed in range(1, tcfg.ensemble_members):
            model, *_ = run_variant(best, chosen[best], spec, data, tcfg, seed, out / "mlp" / best / f"member_{seed}",
                                    args.reuse)
            preds[best].append(predict(model, data, "validation"))
        mean = average_predictions(preds[best])
        report["best_variant"] = best
        report["ensemble"] = {"variant": best, "spread": ensemble_spread(preds[best], data),
                              "validation_units": unit_metrics(data, mean)}
    trees = out / "report_trees_reference.json"
    if trees.exists():
        report["trees_reference_5_seeds"] = json.loads(trees.read_text(encoding="utf-8"))
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
