"""Phase 6E: does the encoder earn its place? (tests A, D and C's training/scoring)

    python scripts/encoder_value.py                                  # data/ -> artifacts/operators_6e/
    python scripts/encoder_value.py --data-root data_subtier --out artifacts/operators_6e_subtier
    python scripts/encoder_value.py --variants compact-16 features-only --members 3 --quick

Inputs are what a planner knew (no hidden OTIF / availability; planned capacity), see
hgwm.operators.known. Histories are split so the comparison is on histories the models
never saw:
  training     the first histories (default seeds 0-14): weeks 2-182 train, 183-221 stop early
  held out     the last histories (default seeds 15-19): weeks 2-221 scored, never trained on
Test weeks 222-260 are never touched. Variants, each trained as --members independent copies:
  compact-16           the encoder (2,992 weights) + heads
  features-only        no encoder (z = 0)
  compact-16-shuffled  the encoder on a randomly rewired graph (test D; same link counts)
  spec-compact-16      test E: heads read only z + action + exogenous; z = item z joined with its
                       line's z (made) or supplier's z (bought); supplier record on the supplier nodes
  spec-features-only   test E floor: the same inputs with z = 0 (no state information at all)
Any spec-* variant adds the supplier delivery record to the supplier nodes' encoder input.
    python scripts/encoder_value.py --out artifacts/operators_6e_E --variants spec-compact-16 spec-features-only features-only
Writes <out>/mlp/<variant>/member_k, scaler.json, operator tables and report_6e.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_operators import BASELINES, summarise  # noqa: E402
from fit_operators import _spec, artifact_dir, build_tables, run_variant, variants  # noqa: E402

from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.diagnostics.shuffle import shuffle_edges  # noqa: E402
from hgwm.encoder.config import load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.graph.schema import SUP, load_schema  # noqa: E402
from hgwm.operators.evaluate import average_predictions, unit_metrics  # noqa: E402
from hgwm.operators.history import OperatorTables  # noqa: E402
from hgwm.operators.known import KnownTables, with_supplier_record  # noqa: E402
from hgwm.operators.train import TrainingData, predict  # noqa: E402

HOLDOUT = "holdout"
SHUFFLE_SEED = 6
SHOCKS = {"supply_short", "unreliable", "line_outage", "execution_pause", "demand_spike", "demand_dip", "subtier"}
ENCODER, NO_ENCODER, SHUFFLED = "compact-16", "features-only", "compact-16-shuffled"
SPEC_ENCODER, SPEC_NO_ENCODER = "spec-compact-16", "spec-features-only"
DR_MEASURES = {"allocation units, rationed": "allocation error on rationed rows (units)",
               "delay log loss": "late-order log loss"}
DR_GAIN, DR_WORSE = 0.05, 0.02


def mark_holdout(tables: OperatorTables, holdout: set[str]) -> OperatorTables:
    def tag(df: pd.DataFrame) -> pd.DataFrame:
        held = df["dataset"].isin(holdout) & df["split"].isin(["train", "validation"])
        return df.assign(split=np.where(held, HOLDOUT, df["split"]))
    return OperatorTables(*(tag(getattr(tables, a)) for a in ("allocation", "production", "yield_", "lead_time")))


def _window_filter(keys: set):
    return lambda df: np.array([(d, int(w)) in keys for d, w in zip(df["dataset"], df["week"])])


def subtier_weeks(names: list[str], data_root: Path) -> set:
    """(dataset, week) inside a hidden sub-supplier episode (test C data only)."""
    keys = set()
    for name in names:
        f = data_root / name / "diagnostics_subtier.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples(index=False):
                keys.update((name, w) for w in range(int(r.week_start), int(r.week_end) + 1))
    return keys


def shock_filter(names: list[str], data_root: Path):
    keys = subtier_weeks(names, data_root)
    for name in names:
        f = artifact_dir("splits", data_root, name).parent / f"{name}_events.csv"
        if f.exists():
            ev = pd.read_csv(f)
            for r in ev[ev["type"].isin(SHOCKS)].itertuples(index=False):
                keys.update((name, w) for w in range(int(r.week_start), int(r.week_end) + 1))
    return _window_filter(keys)


def record_on_suppliers(tensors: dict, data_root: Path) -> dict:
    """Test E: append the supplier delivery record to every dataset's supplier nodes."""
    schema = load_schema(ROOT / "config" / "network.yaml")
    prefix = schema.node_types[SUP].id_prefix
    return {n: with_supplier_record(t, KnownTables.from_dataset(load_dataset(data_root / n)), prefix)
            for n, t in tensors.items()}


def dr_verdict(results: dict) -> dict:
    """Rule DR on the held-out histories (the rollout measure is added by the back-test)."""
    out = {}
    for enc_name, base_name in ((ENCODER, NO_ENCODER), (SPEC_ENCODER, NO_ENCODER), (SPEC_ENCODER, SPEC_NO_ENCODER)):
        enc, base = results.get(enc_name), results.get(base_name)
        if enc is None or base is None:
            continue
        for label, text in DR_MEASURES.items():
            e, b = enc[label]["ensemble"], base[label]["ensemble"]
            out.setdefault(f"{enc_name} vs {base_name}", {})[text] = {"encoder": e, "other": b,
                                                                       "encoder_gain": (b - e) / b}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "operators_6e"))
    ap.add_argument("--holdout", type=int, default=5, help="number of last histories held out")
    ap.add_argument("--variants", nargs="*", default=[ENCODER, NO_ENCODER, SHUFFLED])
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--rebuild-tables", action="store_true")
    ap.add_argument("--quick", action="store_true", help="3 epochs (smoke run)")
    args = ap.parse_args(argv)
    data_root, out = ROOT / args.data_root, Path(args.out)
    names = sorted((p.name for p in data_root.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    held = names[-args.holdout:]
    train_names = names[:-args.holdout]
    mcfg = load_model_config(ROOT / "config" / "model.yaml")
    tcfg = mcfg.operators.model_copy(update={"max_epochs": 3}) if args.quick else mcfg.operators
    splits = load_split_config(ROOT / "config" / "splits.yaml")

    tables, tensors, net = build_tables(names, out, args.rebuild_tables, data_root=data_root)
    tables = mark_holdout(tables, set(held))
    if any(v.startswith("spec-") for v in args.variants):
        tensors = record_on_suppliers(tensors, data_root)
    scaler = fit_scaler(tensors[train_names[0]], state_weeks_for_split(splits, "train"), mcfg.scaling,
                        extra=[tensors[n] for n in train_names[1:]])
    scaler.save(out / "scaler.json")
    bank = build_graph_bank(tensors, scaler)
    shuffled_edges = shuffle_edges(bank.edge_index, SHUFFLE_SEED)
    data = {False: TrainingData.build(tables, bank, net),
            True: TrainingData.build(tables, replace(bank, edge_index=shuffled_edges), net)}
    print(f"Training histories {train_names[0]}..{train_names[-1]} | held out {held[0]}..{held[-1]} | rows: " + ", ".join(
        f"{k} train {len(r.index('train'))} / held out {len(r.index(HOLDOUT))}" for k, r in data[False].rows.items()),
        flush=True)

    enc16 = variants(mcfg.encoder, tcfg.dropout)["compact-16"]
    setup = {ENCODER: (enc16, False, "full", False), NO_ENCODER: (None, False, "full", False),
             SHUFFLED: (enc16, True, "full", False), SPEC_ENCODER: (enc16, False, "spec", True),
             SPEC_NO_ENCODER: (None, False, "spec", False)}
    slices = {"held-out histories": (HOLDOUT, {}),
              "held-out, disruption weeks": (HOLDOUT, {"row_filter": shock_filter(held, data_root)}),
              "training histories, validation weeks": ("validation", {})}
    episodes = subtier_weeks(held, data_root)
    if episodes:
        slices["held-out, sub-supplier episode weeks"] = (HOLDOUT, {"row_filter": _window_filter(episodes)})
    report = {"data_root": args.data_root, "training": train_names, "held_out": held, "members": args.members,
              "shuffle_seed": SHUFFLE_SEED, "results": {}, "baselines": {}}
    for v in args.variants:
        enc, shuffled, feature_set, context = setup[v]
        spec = {**_spec(tensors[names[0]], enc, tcfg.hidden, tcfg.dropout), "inputs": "known (6E)",
                "feature_set": feature_set, "context": context,
                "training_histories": train_names, "shuffled_edges": shuffled,
                **({"edge_index": {"|".join(k): e.tolist() for k, e in shuffled_edges.items()}} if shuffled else {})}
        preds = {s: [] for s in {sp for sp, _ in slices.values()}}
        for k in range(args.members):
            model, *_ = run_variant(v, enc, spec, data[shuffled], tcfg, k, out / "mlp" / v / f"member_{k}", reuse=True)
            for s in preds:
                preds[s].append(predict(model, data[shuffled], s))
        for sl, (split, kw) in slices.items():
            per = [unit_metrics(data[shuffled], p, **kw) for p in preds[split]]
            ens = unit_metrics(data[shuffled], average_predictions(preds[split]), **kw)
            report["results"].setdefault(sl, {})[v] = summarise(per, ens)
            report["results"][sl][v]["rows"] = {"allocation": per[0]["allocation"]["rows"],
                                                "rationed": per[0]["allocation"]["rationed_rows"],
                                                "orders": per[0]["lead_time"]["orders"]}
            report["baselines"].setdefault(sl, {label: float(ens[op][key]) for label, (op, key) in BASELINES.items()})
    report["dr_one_step_held_out"] = dr_verdict(report["results"].get("held-out histories", {}))
    (out / "report_6e.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for sl, res in report["results"].items():
        print(f"\n== {sl}  (baselines: " + ", ".join(f"{k} {v:.3f}" for k, v in report["baselines"][sl].items()) + ")")
        for v, m in res.items():
            print(f"  {v:22s} " + " | ".join(f"{label.split(' (')[0]} {x['ensemble']:.3f} ({x['mean']:.3f}±{x['std']:.3f})"
                                             for label, x in m.items() if label != "rows") + f" | rows {m['rows']}")
    print("\nDR (one step, held out): " + json.dumps(report["dr_one_step_held_out"], indent=1))
    print(f"Wrote {out / 'report_6e.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
