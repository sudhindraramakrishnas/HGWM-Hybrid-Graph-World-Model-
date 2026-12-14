"""Phase 6F.8b: fit the residual pools that calibrate the world model's rollout bands.

    python scripts/fit_residuals.py --world artifacts/outlook_6g_pretrain --variant snapshot_full

For each trained copy (member_k), predict the one-week operator outputs on the TRAINING seeds'
validation weeks (183-221 of seeds 0-2; the scoring seeds 3-7 are never used), and keep the
residuals actual - predicted for granted share, throughput, yield and fill, binned by the
predicted value (hgwm.transition.residuals). Pooled over the copies. Also the outcomes of the
purchase orders open at the close of each validation week (183-213), per supplier: weeks late vs
the planner's expected week and share delivered. Writes <world>/mlp/<variant>/residuals.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from encoder_value import mark_holdout
from fit_operators import build_tables
from outlook_6g import build_inputs, snapshot_bank

from hgwm.data.splits import load_split_config
from hgwm.encoder.config import load_model_config
from hgwm.graph.schema import load_schema
from hgwm.operators.conditions import physics_bank
from hgwm.operators.model import load_operator_model
from hgwm.operators.train import TrainingData, predict
from hgwm.transition.history import HistoryWorld, customer_patience
from hgwm.transition.residuals import (
    RESIDUALS_FILE,
    OpenOrderPool,
    ResidualPool,
    ResidualPools,
)

TARGET = {"allocation": "granted_share", "production": "throughput", "yield": "yield"}
SPLIT = "validation"
OPEN_WEEKS = range(183, 214)        # validation state weeks (an 8-week rollout from 213 ends at 221)


def open_order_outcomes(world: HistoryWorld, weeks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(supplier index, weeks late vs expected, share delivered) of every PO open at the close of a week."""
    rc = world.rc
    sup_of = rc.supplier_matrix.argmax(-1)
    rows = []
    for w in weeks:
        actual, known = world.state_at(w).book, world.state_at(w, known_only=True).book
        mask = known.open_at(w) & rc.po_rows.unsqueeze(-1) & (known.qty > 0)
        n, s = np.nonzero(mask.numpy())
        delay = (actual.arrival - known.arrival).numpy()[n, s]
        fill = (actual.delivered / known.qty.clamp_min(1e-9)).numpy()[n, s]
        rows.append(np.stack([sup_of.numpy()[n], delay, fill], axis=-1))
    out = np.concatenate(rows) if rows else np.zeros((0, 3))
    return out[:, 0].astype(int), out[:, 1], out[:, 2]


def member_residuals(model, data) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Operator -> (predicted, actual) on the validation rows."""
    pred = predict(model, data, SPLIT)
    out = {}
    for op, col in TARGET.items():
        frame = data.rows[op].frame.iloc[pred[op]["rows"]]
        out[op] = (np.asarray(pred[op]["pred"], dtype=np.float64), frame[col].to_numpy(np.float64))
    lt = data.rows["lead_time"].frame.iloc[pred["lead_time"]["rows"]]
    out["fill"] = (np.asarray(pred["lead_time"]["fill"], dtype=np.float64), lt["fill"].to_numpy(np.float64))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", default=str(ROOT / "artifacts" / "outlook_6g_pretrain"))
    ap.add_argument("--variant", default="snapshot_full")
    ap.add_argument("--data-root", default=str(ROOT / "data_large"))
    ap.add_argument("--tables", default=str(ROOT / "artifacts" / "operators_6f_v31"))
    ap.add_argument("--train-seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--gen-config", default="config/data_gen_large.yaml")
    args = ap.parse_args(argv)
    world, data_root = Path(args.world), Path(args.data_root)
    members = sorted((world / "mlp" / args.variant).glob("member_*"))
    if not members:
        print(f"ERROR: no members under {world / 'mlp' / args.variant}", file=sys.stderr)
        return 1
    names = sorted((p.name for p in data_root.glob("seed_*") if p.is_dir()), key=lambda n: int(n.split("_")[1]))
    train = [f"seed_{k}" for k in args.train_seeds]
    tables, tensors, net = build_tables(names, Path(args.tables), False, data_root=data_root)
    tables = mark_holdout(tables, set(names) - set(train))
    scratch = world / "residual_fit"
    rich, bank = build_inputs(names, tensors, data_root, train, load_split_config(ROOT / "config" / "splits.yaml"),
                              load_model_config(ROOT / "config" / "model.yaml"), scratch, inputs="compact")
    bank = physics_bank(tables.allocation, bank, net)
    if args.variant.startswith("snapshot"):
        bank = snapshot_bank(bank, rich[names[0]].feature_names)
    data = TrainingData.build(tables, bank, net, emphasis=True)
    pairs: dict[str, list] = {}
    for m in members:
        model, _ = load_operator_model(m)
        for op, pa in member_residuals(model, data).items():
            pairs.setdefault(op, []).append(pa)
    pools, notes = {}, {"members": [m.name for m in members], "split": SPLIT, "seeds": train}
    for op, parts in pairs.items():
        p = np.concatenate([a for a, _ in parts])
        y = np.concatenate([b for _, b in parts])
        pools[op] = ResidualPool.fit(p, y)
        r = y - p
        notes[op] = {"rows": len(p), "mean": float(np.mean(r)), "std": float(np.std(r)),
                     "bins": len(pools[op].residuals)}
        print(f"  {op:10s} rows {len(p):6d} | residual mean {np.mean(r):+.4f} sd {np.std(r):.4f} | "
              f"bin sd {np.round(pools[op].spread(), 3).tolist()}")
    schema = load_schema(ROOT / "config" / "network.yaml")
    patience = customer_patience(ROOT / args.gen_config)
    parts = [open_order_outcomes(HistoryWorld.load(ROOT, n, schema, patience, data_root.name), OPEN_WEEKS)
             for n in train]
    sup, delay, fill = (np.concatenate(x) for x in zip(*parts))
    n_sup = int(HistoryWorld.load(ROOT, train[0], schema, patience, data_root.name).rc.supplier_matrix.shape[1])
    open_orders = OpenOrderPool.fit(sup, delay, fill, n_sup)
    notes["open_orders"] = {"orders": len(delay), "late_share": float(np.mean(delay > 0)),
                            "mean_delay": float(np.mean(delay)), "short_share": float(np.mean(fill < 0.999))}
    print(f"  open POs   rows {len(delay):6d} | late {np.mean(delay > 0):.1%} | mean delay {np.mean(delay):+.2f} wk"
          f" | short {np.mean(fill < 0.999):.1%}")
    out = world / "mlp" / args.variant / RESIDUALS_FILE
    ResidualPools(pools, 0.0, notes, open_orders).save(out)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
