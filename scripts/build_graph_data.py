"""Build graph data from MDM + transactional CSVs.

    python scripts/build_graph_data.py --data data/pilot --out artifacts/graph/pilot

Writes to --out:
  nodes.csv, edges.csv                 static graph with stable indices
  panel_<type>.parquet                 weekly node features per node type
  panel_global.parquet                 weekly graph-level exogenous features
  graph_tensors.npz / .json            x[T, N, F] per type + edge indices (+reverse)
  reconciliation.csv                   cross-table data-quality differences
  manifest.json                        schema version, source hashes, counts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.etl import build_panels  # noqa: E402
from hgwm.data.loader import DatasetError, load_dataset  # noqa: E402
from hgwm.graph.build_graph import build_static_graph, compare_with_gnn_edges  # noqa: E402
from hgwm.graph.schema import SchemaError, load_schema  # noqa: E402
from hgwm.graph.snapshots import build_graph_tensors, save_graph_tensors  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        schema = load_schema(args.schema)
        ds = load_dataset(args.data)
        graph = build_static_graph(ds, schema)
        panels = build_panels(ds, graph, schema)
        tensors = build_graph_tensors(graph, panels, schema)
    except (DatasetError, SchemaError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _nodes_frame(graph).to_csv(out / "nodes.csv", index=False)
    _edges_frame(graph).to_csv(out / "edges.csv", index=False)
    for node_type, panel in panels.by_type.items():
        panel.to_parquet(out / f"panel_{node_type}.parquet", index=False)
    panels.global_.to_parquet(out / "panel_global.parquet", index=False)
    save_graph_tensors(tensors, out)
    panels.reconciliation.to_csv(out / "reconciliation.csv", index=False)

    edge_check = (compare_with_gnn_edges(graph, ds.table("gnn_edges"))
                  if ds.has("gnn_edges") else None)
    manifest = _manifest(args, ds, graph, panels, tensors, edge_check)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _print_summary(manifest, out)
    return 0


def _parse(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "pilot"), help="folder with mdm_*/tx_* CSVs")
    p.add_argument("--schema", default=str(ROOT / "config" / "network.yaml"))
    p.add_argument("--out", default=str(ROOT / "artifacts" / "graph" / "pilot"))
    return p.parse_args(argv)


def _nodes_frame(graph) -> pd.DataFrame:
    return pd.DataFrame([
        {"node_type": t, "index": i, "node_id": nid, "key": graph.key_of[nid],
         "bom_level": graph.bom_level.get(graph.key_of[nid], "") if t == "ns" else ""}
        for t, ids in graph.node_ids.items() for i, nid in enumerate(ids)])


def _edges_frame(graph) -> pd.DataFrame:
    rows = []
    for rel, e in graph.edges.items():
        src_ids, dst_ids = graph.node_ids[e.src_type], graph.node_ids[e.dst_type]
        rows += [{"relation": rel, "src_type": e.src_type, "src_index": int(s),
                  "src_node": src_ids[s], "dst_type": e.dst_type, "dst_index": int(d),
                  "dst_node": dst_ids[d], "attr": float(a)}
                 for s, d, a in zip(e.src, e.dst, e.attr)]
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(args, ds, graph, panels, tensors, edge_check) -> dict:
    recon = panels.reconciliation.groupby("check").size().to_dict() if len(panels.reconciliation) else {}
    return {
        "source_dir": str(Path(args.data).resolve()),
        "schema_file": str(Path(args.schema).resolve()),
        "source_sha256": {p.name: _sha256(p) for p in sorted(Path(args.data).glob("*.csv"))
                          if p.name != "events_ground_truth.csv"},
        "weeks": [int(tensors.weeks[0]), int(tensors.weeks[-1])],
        "as_of_week": int(tensors.weeks[-1]),
        "node_counts": {t: len(ids) for t, ids in graph.node_ids.items()},
        "edge_counts": {"__".join(k): int(v.shape[1]) for k, v in tensors.edge_index.items()},
        "feature_names": {t: list(n) for t, n in tensors.feature_names.items()},
        "global_feature_names": list(tensors.global_feature_names),
        "pipeline_buckets": panels.n_buckets,
        "bom_levels": dict(graph.bom_level),
        "gnn_edges_file_consistent": None if edge_check is None else bool(edge_check.empty),
        "reconciliation_issue_counts": {k: int(v) for k, v in recon.items()},
    }


def _print_summary(m: dict, out: Path) -> None:
    print(f"Graph data written to {out}")
    print(f"  weeks {m['weeks'][0]}..{m['weeks'][1]} | nodes {m['node_counts']}")
    print("  features per type: " + ", ".join(f"{t}={len(n)}" for t, n in m["feature_names"].items())
          + f" | global={len(m['global_feature_names'])} | pipeline buckets L={m['pipeline_buckets']}")
    print(f"  edge sets (incl. reverse): {len(m['edge_counts'])}")
    print(f"  gnn_edges.csv consistent with master data: {m['gnn_edges_file_consistent']}")
    if m["reconciliation_issue_counts"]:
        print("  data-quality differences (see reconciliation.csv):")
        for check, n in m["reconciliation_issue_counts"].items():
            print(f"    {check}: {n}")


if __name__ == "__main__":
    raise SystemExit(main())
