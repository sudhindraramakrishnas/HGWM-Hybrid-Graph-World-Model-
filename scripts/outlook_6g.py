"""Phase 6G: train the world encoder with the outlook heads (G1-G7) and score them on held-out seeds.

    python scripts/outlook_6g.py                        # history + snapshot variants, 1 copy each
    python scripts/outlook_6g.py --members 3
    python scripts/outlook_6g.py --quick                # 3 epochs (smoke run)

Training rule (user, 2026-11-22): fit on seeds 0-2 only; seeds 3-7 are scored, never trained on.
Variants (both: 6F world encoder with dropout 0.5 on h, the 6G history inputs, supplier attention,
outlook heads trained jointly with the 6F operators):
  history    as above
  snapshot   every history input zeroed (hist_* columns and the delivery record): what the
             outlook can do from one week's snapshot, so the gain from history is measured
Scores per outlook column on held-out seeds (weeks 2-221, 4-week windows inside the split):
the model vs the history rule, vs a constant (training mean) and vs the snapshot variant (loss
relative to the rule, MAE or Brier); G3 also vs the DP forecast; G2 = supplier late share on
weeks just before a "follower" supplier's sub-supplier episode starts (diagnostics_subtier).
Writes <out>/report_6g.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_operators import summarise  # noqa: E402
from encoder_value import HOLDOUT, mark_holdout  # noqa: E402
from fit_operators import build_tables  # noqa: E402
from world_encoder import WORLD_EPOCHS, WORLD_PATIENCE, _value, train_member, world_spec  # noqa: E402

from hgwm.data.feature_roles import GLOBAL  # noqa: E402
from hgwm.data.loader import load_dataset  # noqa: E402
from hgwm.data.splits import load_split_config  # noqa: E402
from hgwm.encoder.config import load_model_config  # noqa: E402
from hgwm.encoder.dataset import build_graph_bank  # noqa: E402
from hgwm.encoder.normalize import fit_scaler, state_weeks_for_split  # noqa: E402
from hgwm.encoder.history_summary import compact_history  # noqa: E402
from hgwm.encoder.outlook_heads import outlook_bank, predict_outlook, rule_output, score  # noqa: E402
from hgwm.encoder.outlook_state import history_columns, with_outlook_state  # noqa: E402
from hgwm.encoder.rich_state import with_rich_state  # noqa: E402
from hgwm.encoder.pretrain import PretrainConfig, pretrain_encoder  # noqa: E402
from hgwm.encoder.world import WorldConfig, build_world_model  # noqa: E402
from hgwm.operators.model import load_operator_model, save_operator_model  # noqa: E402
from hgwm.graph.schema import NS, RES, SUP, load_schema  # noqa: E402
from hgwm.operators.conditions import ConditionScaler, attach_world, build_conditions, physics_bank  # noqa: E402
from hgwm.operators.evaluate import average_predictions, unit_metrics  # noqa: E402
from hgwm.operators.known import RECORD_FEATURES  # noqa: E402
from hgwm.operators.outlook import OUTLOOK, OUTLOOK_TYPES, build_outlook, columns, horizon_mask  # noqa: E402
from hgwm.operators.train import TrainingData, predict, train_operator_model  # noqa: E402

HISTORY_V, SNAPSHOT_V = "history", "snapshot"
SCORED_LAST_WEEK = 221
FOLLOWER_GAP = 8          # a supplier whose episode starts within 8 weeks after a sibling's is a follower
EPISODE_TAIL = 4          # late orders of an episode arrive up to 4 weeks after it ends
HORIZON_WEEKS = 4


def build_inputs(names, tensors, data_root: Path, train_names, splits, mcfg, out: Path, inputs: str = "raw"):
    """Rich + 6G state (raw hist_* lags, or compact sum_* summaries), conditions, world bank with
    physics and outlook targets."""
    schema = load_schema(ROOT / "config" / "network.yaml")
    rich, arrays, outlook = {}, {}, {}
    for n in names:
        ds = load_dataset(data_root / n)
        rich[n] = (compact_history(tensors[n], ds, schema) if inputs == "compact"
                   else with_outlook_state(with_rich_state(tensors[n], ds, schema), ds, schema))
        arrays[n] = build_conditions(ds, rich[n], schema)
        keys = {t: [i[len(schema.node_types[t].id_prefix):] for i in rich[n].node_ids[t]] for t in OUTLOOK_TYPES}
        outlook[n] = build_outlook(ds, rich[n].weeks, keys)
    weeks = state_weeks_for_split(splits, "train")
    scaler = fit_scaler(rich[train_names[0]], weeks, mcfg.scaling, extra=[rich[n] for n in train_names[1:]])
    fit_rows = [(np.asarray(rich[n].weeks) >= weeks[0]) & (np.asarray(rich[n].weeks) <= weeks[1]) for n in train_names]
    cscaler = ConditionScaler.fit([arrays[n] for n in train_names], fit_rows)
    out.mkdir(parents=True, exist_ok=True)
    scaler.save(out / "scaler_world.json")
    cscaler.save(out / "condition_scaler.json")
    bank = attach_world(build_graph_bank(rich, scaler), arrays, cscaler,
                        lambda x: scaler.transform(GLOBAL, x), tensors[names[0]].edge_attr)
    return rich, outlook_bank(bank, outlook, train_names)


def snapshot_bank(bank, feature_names):
    """History inputs set to 0 (= their training mean after scaling)."""
    pos = history_columns(dict(feature_names), extra={SUP: tuple(RECORD_FEATURES)})
    x = {}
    for t, v in bank.x.items():
        v = v.clone()
        if pos.get(t):
            v[..., pos[t]] = 0.0
        x[t] = v
    return replace(bank, x=x)


def scored_rows(bank, held) -> tuple[np.ndarray, np.ndarray]:
    """Graph rows of the held-out seeds with a full 4-week window inside weeks 2-221, and their weeks."""
    weeks = np.asarray(bank.weeks)
    ok = horizon_mask(weeks) & (weeks + 1 <= SCORED_LAST_WEEK)
    idx = {n: i for i, n in enumerate(bank.names)}
    rows = np.concatenate([bank.rows(np.full(ok.sum(), idx[n]), weeks[ok]) for n in held])
    return rows, np.tile(weeks[ok], len(held))


def episode_masks(data_root: Path, held, weeks_rep: np.ndarray, sup_keys: list[str]) -> dict[str, np.ndarray]:
    """[R, n_sup] masks from the hidden sub-supplier episodes (scoring only; never model inputs).

    affected  the window k..k+3 overlaps the supplier's affected weeks (episode + EPISODE_TAIL after:
              late orders arrive after the episode)
    g2        affected, the supplier is a follower (a sibling fed by the same sub-supplier started
              earlier) and its own record has seen at most one episode week (w <= start): the
              common cause is visible only through the sibling"""
    per = len(weeks_rep) // len(held)
    out = {k: np.zeros((len(weeks_rep), len(sup_keys)), dtype=bool) for k in ("affected", "g2")}
    for d, name in enumerate(held):
        path = data_root / name / "diagnostics_subtier.csv"
        if not path.exists():
            continue
        ep = pd.read_csv(path)
        w = weeks_rep[d * per:(d + 1) * per]
        for r in ep.itertuples(index=False):
            if r.supplier not in sup_keys:
                continue
            col = sup_keys.index(r.supplier)
            hit = (w + 1 <= r.week_end + EPISODE_TAIL) & (w + HORIZON_WEEKS >= r.week_start)
            out["affected"][d * per:(d + 1) * per, col] |= hit
            sib = ep[(ep["source"] == r.source) & (ep["supplier"] != r.supplier)
                     & (ep["week_start"] < r.week_start) & (ep["week_start"] >= r.week_start - FOLLOWER_GAP)]
            if not sib.empty:
                out["g2"][d * per:(d + 1) * per, col] |= hit & (w <= r.week_start)
    return out


def _cells(bank, t: str, j: int, rows: np.ndarray, extra: np.ndarray | None = None):
    y = bank.outlook.target[t][rows][..., j]
    ok = torch.isfinite(y)
    if extra is not None:
        ok &= torch.from_numpy(extra)
    return y, ok


def score_outlook(bank, rows, preds: dict, mask_extra: dict | None = None) -> dict:
    """Column -> {variant / rule / constant / forecast -> score} on the scored rows."""
    ob, res = bank.outlook, {}
    train = ob.train_rows
    for t in OUTLOOK_TYPES:
        for j, col in enumerate(columns(t)):
            y, ok = _cells(bank, t, j, rows, (mask_extra or {}).get(col.name))
            if not ok.any():
                continue
            yv = y[ok]
            entry = {v: score(col, torch.from_numpy(p[col.name])[ok], yv) for v, p in preds.items()}
            base = ob.base[t][rows][..., j][ok]
            entry["rule"] = score(col, rule_output(col, base, ob.spread), yv)
            yt = ob.target[t][train][..., j]
            const = torch.full_like(base, float(torch.nanmean(yt)))
            entry["constant"] = score(col, rule_output(col, const, ob.spread), yv)
            if col.group == "G3":
                entry["forecast"] = score(col, rule_output(col, torch.zeros_like(base), ob.spread), yv)
            res[col.name] = entry
    return res


def pretrained_member(v, spec, data, bank, feature_names, tcfg, k, out: Path, finetune: str, reuse: bool,
                      quick: bool, curves: bool = False):
    """6F.4b: pre-train the encoder (cached per variant and copy), then fine-tune with the heads.
    With `reuse`, a saved fine-tuned copy is loaded as it is (adding copies keeps the old ones)."""
    saved = out / "mlp" / f"{v}_{finetune}" / f"member_{k}"
    if reuse and (saved / "model.json").exists():
        model, meta = load_operator_model(saved)
        return model, meta["best_epoch"], meta.get("seconds"), "loaded", {"loaded": str(saved)}
    model = build_world_model(spec["in_dims"], spec["n_nodes"], [tuple(e) for e in spec["edge_types"]],
                              spec["global_dim"], spec["cond_dims"], WorldConfig(**spec["world"]))
    cache = out / "pretrain" / v / f"member_{k}.pt"
    pre_history: list = []
    if reuse and cache.exists():
        model.load_state_dict(torch.load(cache, weights_only=True))
        pre = {"loaded": str(cache)}
    else:
        pcfg = PretrainConfig(max_epochs=3) if quick else PretrainConfig()
        pre = pretrain_encoder(model, bank, feature_names, data.graphs("train"), data.graphs("validation"), pcfg, seed=k)
        pre_history = pre.get("history", [])
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), cache)
        pre = {k2: v2 for k2, v2 in pre.items() if k2 != "history"}
    print(f"  {v} member {k} pre-training: {pre}", flush=True)
    ft = tcfg.model_copy(update={"encoder_lr_scale": 0.0 if finetune == "frozen" else 0.1})
    res = train_operator_model(model, data, ft, seed=k, track_train=curves)
    save_operator_model(res.model, saved, {**spec, "variant": v, "finetune": finetune, "seed": k,
                                           "best_epoch": res.best_epoch})
    (saved / "history.json").write_text(json.dumps({"pretrain": pre_history, "finetune": res.history}, indent=1),
                                        encoding="utf-8")
    return res.model, res.best_epoch, round(res.seconds), f"pre-trained + {finetune} fine-tune", pre


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data_large")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "outlook_6g"))
    ap.add_argument("--tables", default=str(ROOT / "artifacts" / "operators_6f"), help="cached operator tables")
    ap.add_argument("--train-seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="*", default=[HISTORY_V, SNAPSHOT_V])
    ap.add_argument("--members", type=int, default=1)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--curves", action="store_true", help="also score the train split each epoch (history.json)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--inputs", choices=("raw", "compact"), default="raw",
                    help="history inputs: raw 8-week lags (6G.2) or compact summaries (6G.6)")
    ap.add_argument("--world", nargs="*", default=[], help="WorldConfig overrides, e.g. outlook_weight=0.5")
    ap.add_argument("--pretrain", action="store_true", help="6F.4b: pre-train the encoder on next week's state first")
    ap.add_argument("--finetune", choices=("full", "frozen"), default="full",
                    help="after pre-training: encoder at lr/10 (full) or frozen")
    args = ap.parse_args(argv)
    data_root, out = ROOT / args.data_root, Path(args.out)
    names = sorted((p.name for p in data_root.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    train_names = [f"seed_{k}" for k in args.train_seeds]
    if len(train_names) > 3:
        raise SystemExit("training-data rule: at most 3 seeds (15 years)")
    held = [n for n in names if n not in train_names]
    mcfg = load_model_config(ROOT / "config" / "model.yaml")
    tcfg = mcfg.operators
    tcfg = tcfg.model_copy(update={"max_epochs": 3} if args.quick else {"max_epochs": WORLD_EPOCHS, "patience": WORLD_PATIENCE})
    splits = load_split_config(ROOT / "config" / "splits.yaml")

    tables, tensors, net = build_tables(names, Path(args.tables), False, data_root=data_root)
    tables = mark_holdout(tables, set(held))
    rich, bank = build_inputs(names, tensors, data_root, train_names, splits, mcfg, out, args.inputs)
    bank = physics_bank(tables.allocation, bank, net)
    first = next(iter(rich.values()))
    banks = {HISTORY_V: bank, SNAPSHOT_V: snapshot_bank(bank, first.feature_names)}
    over = {k: _value(v) for k, v in (s.split("=", 1) for s in args.world)}
    wcfg = WorldConfig(head_hidden=tcfg.hidden, head_dropout=tcfg.dropout, latent_dropout=0.5, outlook=True,
                       supplier_attention=True, **over)
    spec = world_spec(rich, wcfg)
    rows, weeks_rep = scored_rows(bank, held)
    prefix = load_schema(ROOT / "config" / "network.yaml").node_types[SUP].id_prefix
    sup_keys = [i[len(prefix):] for i in first.node_ids[SUP]]
    masks = episode_masks(data_root, held, weeks_rep, sup_keys)
    print(f"Training {train_names} | scoring {held} | scored weeks {len(rows)} | episode cells "
          f"{int(masks['affected'].sum())}, G2 cells {int(masks['g2'].sum())}", flush=True)

    report = {"inputs": args.inputs, "training": train_names, "held_out": held, "members": args.members, "world": wcfg.to_dict(),
              "training_runs": {}, "operators": {}, "outlook": {}, "g2": {}}
    outlook_preds = {}
    for v in args.variants:
        data = TrainingData.build(tables, banks[v], net, emphasis=True)
        op_preds, ol_preds = [], []
        for k in range(1 if args.quick else args.members):
            if args.pretrain:
                model, best, secs, how, pre = pretrained_member(v, spec, data, banks[v], first.feature_names, tcfg, k,
                                                                out, args.finetune, args.reuse, args.quick,
                                                                args.curves)
                report.setdefault("pretraining", {}).setdefault(v, []).append(pre)
            else:
                model, best, secs, how = train_member(v, spec, data, tcfg, k, out / "mlp" / v / f"member_{k}",
                                                      args.reuse)
            report["training_runs"].setdefault(v, []).append({"member": k, "best_epoch": best, "seconds": secs})
            print(f"  {v} member {k} ({how}): best epoch {best}, {secs}s", flush=True)
            op_preds.append(predict(model, data, HOLDOUT))
            ol_preds.append(predict_outlook(model, banks[v], rows))
        per = [unit_metrics(data, p) for p in op_preds]
        report["operators"][v] = summarise(per, unit_metrics(data, average_predictions(op_preds)))
        outlook_preds[v] = {c.name: np.mean([p[c.name] for p in ol_preds], axis=0) for c in OUTLOOK}
    report["outlook"] = score_outlook(bank, rows, outlook_preds)
    g1 = ("late_share", "delay", "short_share")
    for sl, m in masks.items():
        part = score_outlook(bank, rows, outlook_preds, mask_extra={c: m for c in g1})
        report["g2"][sl] = {c: part[c] for c in g1 if c in part}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_6g.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report, args.variants)
    print(f"Wrote {out / 'report_6g.json'}")
    return 0


def print_report(report: dict, variants) -> None:
    print("\n== Outlook, held-out seeds: loss relative to the history rule (1.0 = rule; lower is better)")
    head = ["column", "group", "n", *variants, "constant", "forecast", "MAE/Brier " + " / ".join([*variants, "rule"])]
    print(" | ".join(head))
    group = {c.name: c.group for c in OUTLOOK}
    for name, e in report["outlook"].items():
        rule = e["rule"]["loss"]
        rel = [f"{e[v]['loss'] / rule:.3f}" for v in variants if v in e]
        key = "brier" if "brier" in e["rule"] else "mae"
        print(f"{name:13s} | {group[name]} | {e['rule']['n']:5d} | " + " | ".join(rel)
              + f" | {e['constant']['loss'] / rule:.3f} | "
              + (f"{e['forecast']['loss'] / rule:.3f}" if "forecast" in e else "  -  ") + " | "
              + " / ".join(f"{e[v][key]:.3f}" for v in [*variants, "rule"] if v in e))
    titles = {"affected": "all suppliers, windows in sub-supplier episode weeks (+4 after)",
              "g2": "G2: follower suppliers, before their own record shows the episode"}
    for sl, cols in report["g2"].items():
        for c, e in cols.items():
            print(f"\n== {titles[sl]} - {c} (n = {e['rule']['n']}, actual mean {e['rule']['mean_actual']:.3f})")
            for v in [*variants, "rule", "constant"]:
                if v in e:
                    print(f"  {v:9s} loss vs rule {e[v]['loss'] / e['rule']['loss']:.3f}  MAE {e[v]['mae']:.3f}"
                          f"  mean predicted {e[v]['mean_pred']:.3f}")
    print("\n== 6F operators, held-out seeds (ensemble)")
    for v, m in report["operators"].items():
        print(f"  {v:9s} " + " | ".join(f"{label.split(' (')[0]} {x['ensemble']:.3f}"
                                         for label, x in m.items() if isinstance(x, dict) and "ensemble" in x))


if __name__ == "__main__":
    raise SystemExit(main())
