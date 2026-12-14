"""Build the network viewer: export every dataset and embed it in ui/template.html.

    python scripts/build_viewer.py                    # data/seed_0..4 + data_large/seed_0 -> ui/network_viewer.html
    python scripts/build_viewer.py --datasets seed_0 data_large/seed_1

The output is one self-contained HTML file (data inline, no server needed).
Rerun it whenever the data is regenerated.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import DatasetError, load_dataset  # noqa: E402
from hgwm.ui.export import export_dataset  # noqa: E402

PLACEHOLDER = "/*__VIEWER_DATA__*/"
SIZE_BUDGET_MB = 12.0     # page limit is 16 MB
DEFAULT_SEEDS = 5          # the viewer shows the first five 7-item seeds ...
DEFAULT_LARGE = ("data_large/seed_0",)   # ... and the larger network's reference seed (Phase 0e)


def seed_text(name: str) -> tuple[str, str]:
    k = name.split("_")[-1]
    if name.startswith("data_large/"):
        return (f"Large network · seed {k}" + (" · reference calendar" if k == "0" else ""),
                "One pump maker's full network (Phase 0e): 10 pumps, 8 made components, 15 bought parts, 4 lines, "
                "12 suppliers. " + ("Events mapped from the 2021–26 reference calendar." if k == "0"
                                    else "Randomly drawn calendar of disruptions."))
    if k == "0":
        return (f"Seed {k} · reference calendar",
                "Events modelled on real 2021–26 conditions (COVID, steel and freight surges, PM-KUSUM tenders, "
                "Diwali shutdowns) on the FY22–FY26 timeline.")
    return (f"Seed {k} · random event calendar",
            "Same network and demand shape as seed 0, with a randomly drawn calendar of disruptions.")


def build(names: list[str], template: Path, out: Path) -> dict:
    seeds = []
    for name in names:
        label, note = seed_text(name)
        path = ROOT / name if "/" in name else ROOT / "data" / name
        seeds.append({"label": label, "note": note, "data": export_dataset(load_dataset(path), name)})
    payload = {
        "built": date.today().isoformat(),
        "note": ("Synthetic data generated for the Hybrid Graph World Model: the 7-item pilot network (7 SKUs, "
                 "2 lines, 3 suppliers) and one pump maker's larger network (33 items, 4 lines, 12 suppliers). "
                 "Weeks run Monday to Sunday; FY = April–March. Numbers are recorded history, not model "
                 "predictions. Built " + date.today().isoformat() + "."),
        "seeds": seeds,
    }
    text = template.read_text(encoding="utf-8")
    if PLACEHOLDER not in text:
        raise ValueError(f"{template} has no {PLACEHOLDER} placeholder")
    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text.replace(PLACEHOLDER, blob), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", help=f"folder names under data/, or <root>/<seed> such as "
                   f"data_large/seed_0 (default: seed_0..seed_{DEFAULT_SEEDS - 1} + {', '.join(DEFAULT_LARGE)})")
    p.add_argument("--template", default=str(ROOT / "ui" / "template.html"))
    p.add_argument("--out", default=str(ROOT / "ui" / "network_viewer.html"))
    args = p.parse_args(argv)
    names = args.datasets or ([f"seed_{i}" for i in range(DEFAULT_SEEDS) if (ROOT / "data" / f"seed_{i}").is_dir()]
                              + [n for n in DEFAULT_LARGE if (ROOT / n).is_dir()])
    try:
        build(names, Path(args.template), Path(args.out))
    except (DatasetError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    size = Path(args.out).stat().st_size / 1e6
    print(f"Viewer written to {args.out} ({size:.2f} MB, {len(names)} dataset(s))")
    if size > SIZE_BUDGET_MB:
        print(f"WARNING: above the {SIZE_BUDGET_MB} MB budget", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
