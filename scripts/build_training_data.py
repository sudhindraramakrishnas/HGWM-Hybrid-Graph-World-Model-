"""Build Phase 2 training data for every dataset: triples, decision examples, splits.

    python scripts/build_training_data.py                      # data/seed_* -> artifacts/
    python scripts/build_training_data.py --datasets seed_0 seed_1

Needs the graph data from scripts/build_graph_data.py (artifacts/graph/<name>/); a
graph built from different CSVs than the ones on disk is refused (stale).

Writes:
  artifacts/triples/<name>/      actions, bookkeeping, capacity, labels_*, next_state (.parquet) + index.json
  artifacts/decisions/<name>.parquet
  artifacts/splits/splits.json             split weeks, rolling-origin folds, hold-out datasets
  artifacts/splits/<name>_weeks.csv        week -> split
  artifacts/splits/<name>_events.csv       answer-key events per split (reporting only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.decisions import build_decisions  # noqa: E402
from hgwm.data.loader import DatasetError, load_dataset, load_ground_truth  # noqa: E402
from hgwm.data.splits import (SplitError, assign_splits, event_windows,  # noqa: E402
                              load_split_config, rolling_origin_folds)
from hgwm.data.triples import build_triples, save_triples  # noqa: E402
from hgwm.graph.build_graph import build_static_graph  # noqa: E402
from hgwm.graph.schema import SchemaError, load_schema  # noqa: E402
from hgwm.graph.snapshots import load_graph_tensors  # noqa: E402


class StaleGraphError(RuntimeError):
    """The saved graph data was built from different source files."""


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    names = args.datasets or sorted(p.name for p in (ROOT / args.data_root).glob("seed_*") if p.is_dir())
    if not names:
        print("ERROR: no datasets found (expected data/seed_*)", file=sys.stderr)
        return 1
    try:
        schema = load_schema(args.schema)
        split_cfg = load_split_config(args.splits)
        out = Path(args.out)
        (out / "splits").mkdir(parents=True, exist_ok=True)
        (out / "splits" / "splits.json").write_text(json.dumps({
            "splits": {k: list(v) for k, v in split_cfg.splits.items()},
            "holdout_seeds": list(split_cfg.holdout_seeds),
            "rolling_origin_folds": rolling_origin_folds(split_cfg),
        }, indent=2), encoding="utf-8")
        for name in names:
            print(_build_one(name, schema, split_cfg, out, ROOT / args.data_root))
    except (DatasetError, SchemaError, SplitError, StaleGraphError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


def _build_one(name: str, schema, split_cfg, out: Path, data_root: Path = ROOT / "data") -> str:
    data_dir, graph_dir = data_root / name, out / "graph" / name
    ds = load_dataset(data_dir)
    _check_fresh(data_dir, graph_dir)
    graph = build_static_graph(ds, schema)
    tensors = load_graph_tensors(graph_dir)
    triples = build_triples(ds, graph, schema, tensors)
    save_triples(triples, out / "triples" / name, extra={"dataset": name, "graph_dir": str(graph_dir)})

    decisions = build_decisions(ds, graph, tensors, triples, name)
    (out / "decisions").mkdir(parents=True, exist_ok=True)
    decisions.to_parquet(out / "decisions" / f"{name}.parquet", index=False)

    weeks = assign_splits(triples.example_weeks, split_cfg)
    weeks.to_csv(out / "splits" / f"{name}_weeks.csv", index=False)
    if (data_dir / "events_ground_truth.csv").exists():
        event_windows(load_ground_truth(data_dir), split_cfg).to_csv(
            out / "splits" / f"{name}_events.csv", index=False)

    counts = weeks["split"].value_counts().to_dict()
    p, lt = triples.labels_production, triples.labels_lead_time
    return (f"  {name}: {len(triples.example_weeks)} examples "
            f"(train {counts.get('train', 0)} / val {counts.get('validation', 0)} / test {counts.get('test', 0)}) | "
            f"production labels {len(p)} ({int(p['rationed'].sum())} rationed) | "
            f"lead-time labels {len(lt)} ({int(lt['censored'].sum())} censored, {int(lt['expedited'].sum())} expedited) | "
            f"decisions {decisions.shape[0]}x{decisions.shape[1]}")


def _check_fresh(data_dir: Path, graph_dir: Path) -> None:
    manifest = graph_dir / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"no graph data in {graph_dir}; run scripts/build_graph_data.py first")
    recorded = json.loads(manifest.read_text(encoding="utf-8"))["source_sha256"]
    for fname, digest in recorded.items():
        path = data_dir / fname
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise StaleGraphError(f"{graph_dir} was built from a different {fname}; "
                                  "rerun scripts/build_graph_data.py")


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", help="folder names under data/ (default: all seed_*)")
    p.add_argument("--schema", default=str(ROOT / "config" / "network.yaml"))
    p.add_argument("--splits", default=str(ROOT / "config" / "splits.yaml"))
    p.add_argument("--out", default=str(ROOT / "artifacts"))
    p.add_argument("--data-root", default="data", help="data folder (e.g. data_subtier -> --out artifacts/data_subtier)")
    return p.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
