"""Generate the synthetic pilot dataset (Shakti-shaped demand), one folder per seed.

    python scripts/gen_synthetic.py --seeds 5 --weeks 260
    python scripts/gen_synthetic.py --first-seed 5 --seeds 15     # add seeds 5..19, keep 0..4

Writes data/seed_<k>/ with the same mdm_*/tx_*/gnn_* files as the pilot dataset
(columns kept, po_id appended to the PO tables), plus calendar, tx_allocation,
tx_expedites, tx_ledger, tx_backlog, tx_production_orders, tx_supplier_quotes,
tx_forecast_snapshots and manifest.json. Seed 0 uses the reference event
calendar; other seeds are randomized.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.datagen.calibration import CalibrationError, load_calibration  # noqa: E402
from hgwm.datagen.config import ConfigError, load_generator_config  # noqa: E402
from hgwm.datagen.generate import generate_seed  # noqa: E402
from hgwm.datagen.simulate import ConservationError  # noqa: E402
from hgwm.datagen.writers import write_tables  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        cfg = load_generator_config(args.config, weeks=args.weeks, num_seeds=args.seeds)
        calib = load_calibration(args.calibration, cfg.demand.growth_bounds, cfg.demand.residual_damping)
    except (ConfigError, CalibrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    out_root = Path(args.out) if args.out else ROOT / cfg.run.output_dir
    if args.first_seed < 0:
        print("ERROR: --first-seed must be >= 0", file=sys.stderr)
        return 1
    seeds = range(args.first_seed, args.first_seed + cfg.run.num_seeds)
    print(f"Generating seeds {seeds.start}..{seeds.stop - 1} x {cfg.run.weeks} weeks -> {out_root}")
    for seed in seeds:
        try:
            result = generate_seed(cfg, calib, seed)
        except ConservationError as exc:
            print(f"ERROR seed {seed}: conservation violated — {exc}", file=sys.stderr)
            return 2
        write_tables(result.tables, result.manifest, out_root / f"seed_{seed}")
        print(_summary(seed, result))
    return 0


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "config" / "data_gen.yaml"))
    p.add_argument("--calibration", default=str(ROOT / "config" / "shakti_calibration.yaml"))
    p.add_argument("--seeds", type=int, default=None, help="number of seeds (overrides config)")
    p.add_argument("--weeks", type=int, default=None, help="weeks per seed (overrides config)")
    p.add_argument("--first-seed", type=int, default=0, help="first seed number (default 0)")
    p.add_argument("--out", default=None, help="output root (default: config run.output_dir)")
    return p.parse_args(argv)


def _summary(seed: int, result) -> str:
    t = result.tables
    dem, bl = t["tx_demand"], t["tx_backlog"]
    acc = {s: 1 - (g.forecast - g.actual).abs().sum() / g.actual.sum() for s, g in dem.groupby("sku")}
    fill = 1 - bl["new_backlog"].sum() / bl["demand"].sum()
    lost = bl["cancelled"].sum() / bl["demand"].sum()
    fates = bl.loc[bl["new_backlog"] > 0].groupby("new_disposition")["new_backlog"].sum().to_dict()
    po = t["tx_purchase_orders"].merge(t["tx_goods_receipts"][["po_id", "actual_week"]], on="po_id")
    dev = po["actual_week"] - po["promised_week"]
    return (f"  seed_{seed}: {len(result.events)} events | forecast accuracy "
            + " ".join(f"{s} {a:.0%}" for s, a in acc.items())
            + f" | fill rate {fill:.1%}, lost sales {lost:.1%} | backlog fates {fates} | "
            f"POs early/on-time/late {(dev < 0).mean():.0%}/{(dev == 0).mean():.0%}/{(dev > 0).mean():.0%} | "
            f"expedites {len(t['tx_expedites'])}")


if __name__ == "__main__":
    raise SystemExit(main())
