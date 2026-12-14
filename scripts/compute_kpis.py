"""Compute the KPI layer for one or more datasets.

    python scripts/compute_kpis.py                       # all data/seed_* and data/pilot
    python scripts/compute_kpis.py --datasets seed_0

Writes artifacts/kpi/<name>/: weekly_<family>.parquet and
summary_<family>_<total|year|quarter>.csv for the families demand, inventory,
production, line, supplier and service; prints a one-line headline per dataset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import DatasetError, load_dataset  # noqa: E402
from hgwm.kpi.report import compute_kpis, headline, save_kpis  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    data = ROOT / args.data_root
    names = args.datasets or sorted(p.name for p in data.iterdir()
                                    if p.is_dir() and (p / "mdm_skus.csv").exists())
    for name in names:
        try:
            report = compute_kpis(load_dataset(data / name))
        except DatasetError as exc:
            print(f"ERROR ({name}): {exc}", file=sys.stderr)
            return 1
        save_kpis(report, Path(args.out) / name)
        h = headline(report)
        acc = " ".join(f"{k[9:]} {v:.0%}" for k, v in h.items() if k.startswith("accuracy_"))
        bias = " ".join(f"{k[5:]} {v:.2f}" for k, v in h.items() if k.startswith("bias_"))
        util = " ".join(f"{k[10:]} {v:.2f}" for k, v in h.items() if k.startswith("peak_util_"))
        print(f"  {name}: forecast accuracy {acc} | bias {bias} | fill rate {h['fill_rate']:.1%} | "
              f"supplier OTIF {h['otif']:.0%} | excess SKU-weeks {h['excess_share']:.0%} | peak util {util}")
    return 0


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", help="folder names under the data folder")
    p.add_argument("--data-root", default="data", help="data folder (e.g. data_subtier, Phase 6E)")
    p.add_argument("--out", default=str(ROOT / "artifacts" / "kpi"))
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
