"""Static graph + weekly panels -> tensors ready for a heterogeneous GNN. [DOC §4.3]

`GraphTensors` holds, for every node type, a float32 array x[T, N, F] (week,
node, feature) in the graph's stable node order, plus static edge indices per
relation — forward and reverse — keyed by PyG triplets (src, relation, dst).

PyTorch Geometric is optional: `to_hetero_data` imports it lazily.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from hgwm.data.etl import Panels
from hgwm.graph.build_graph import StaticGraph
from hgwm.graph.schema import NetworkSchema

EdgeKey = tuple[str, str, str]
_META_FILE = "graph_tensors.json"
_ARRAYS_FILE = "graph_tensors.npz"


@dataclass(frozen=True)
class GraphTensors:
    weeks: np.ndarray                               # [T] int64
    node_ids: Mapping[str, tuple[str, ...]]
    feature_names: Mapping[str, tuple[str, ...]]
    x: Mapping[str, np.ndarray]                     # type -> [T, N, F] float32
    edge_index: Mapping[EdgeKey, np.ndarray]        # [2, E] int64
    edge_attr: Mapping[EdgeKey, np.ndarray]         # [E, 1] float32
    global_feature_names: tuple[str, ...]
    global_x: np.ndarray                            # [T, G] float32

    def week_position(self, week: int) -> int:
        pos = np.flatnonzero(self.weeks == week)
        if pos.size == 0:
            raise KeyError(f"week {week} not in tensors (weeks {self.weeks[0]}..{self.weeks[-1]})")
        return int(pos[0])


def build_graph_tensors(graph: StaticGraph, panels: Panels, schema: NetworkSchema,
                        add_reverse: bool = True) -> GraphTensors:
    weeks = np.asarray(sorted(panels.global_["week"].unique()), dtype=np.int64)
    x, names = {}, {}
    for node_type, panel in panels.by_type.items():
        x[node_type], names[node_type] = _panel_to_array(panel, weeks, graph.node_ids[node_type])
    edge_index, edge_attr = _edge_arrays(graph, schema, add_reverse)
    global_names = tuple(c for c in panels.global_.columns if c != "week")
    g = panels.global_.set_index("week").loc[weeks, list(global_names)].to_numpy(np.float32)
    return GraphTensors(
        weeks=weeks,
        node_ids=graph.node_ids,
        feature_names=MappingProxyType(names),
        x=MappingProxyType(x),
        edge_index=MappingProxyType(edge_index),
        edge_attr=MappingProxyType(edge_attr),
        global_feature_names=global_names,
        global_x=g,
    )


def week_snapshot(tensors: GraphTensors, week: int) -> dict[str, Any]:
    """Plain-NumPy view of one week: node features, edges and global features."""
    t = tensors.week_position(week)
    return {
        "week": week,
        "x": {nt: arr[t] for nt, arr in tensors.x.items()},
        "edge_index": dict(tensors.edge_index),
        "edge_attr": dict(tensors.edge_attr),
        "global_x": tensors.global_x[t],
    }


def to_hetero_data(tensors: GraphTensors, week: int):
    """One week as a `torch_geometric.data.HeteroData` (requires torch_geometric)."""
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError as exc:
        raise ImportError("to_hetero_data needs torch_geometric: "
                          "pip install torch_geometric") from exc
    snap = week_snapshot(tensors, week)
    data = HeteroData()
    for node_type, feats in snap["x"].items():
        data[node_type].x = torch.from_numpy(np.ascontiguousarray(feats))
        data[node_type].node_ids = list(tensors.node_ids[node_type])
    for key, index in snap["edge_index"].items():
        data[key].edge_index = torch.from_numpy(np.ascontiguousarray(index))
        data[key].edge_attr = torch.from_numpy(np.ascontiguousarray(snap["edge_attr"][key]))
    data.global_x = torch.from_numpy(np.ascontiguousarray(snap["global_x"]))
    data.week = week
    return data


def save_graph_tensors(tensors: GraphTensors, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"weeks": tensors.weeks, "global_x": tensors.global_x}
    arrays.update({f"x__{t}": a for t, a in tensors.x.items()})
    arrays.update({f"ei__{'__'.join(k)}": a for k, a in tensors.edge_index.items()})
    arrays.update({f"ea__{'__'.join(k)}": a for k, a in tensors.edge_attr.items()})
    np.savez_compressed(out / _ARRAYS_FILE, **arrays)
    meta = {
        "node_ids": {t: list(ids) for t, ids in tensors.node_ids.items()},
        "feature_names": {t: list(n) for t, n in tensors.feature_names.items()},
        "edge_keys": [list(k) for k in tensors.edge_index],
        "global_feature_names": list(tensors.global_feature_names),
    }
    (out / _META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_graph_tensors(out_dir: str | Path) -> GraphTensors:
    out = Path(out_dir)
    meta_path, arrays_path = out / _META_FILE, out / _ARRAYS_FILE
    if not meta_path.exists() or not arrays_path.exists():
        raise FileNotFoundError(f"No saved graph tensors in {out}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(arrays_path) as z:
        keys = [tuple(k) for k in meta["edge_keys"]]
        return GraphTensors(
            weeks=z["weeks"],
            node_ids=MappingProxyType({t: tuple(v) for t, v in meta["node_ids"].items()}),
            feature_names=MappingProxyType({t: tuple(v) for t, v in meta["feature_names"].items()}),
            x=MappingProxyType({t: z[f"x__{t}"] for t in meta["node_ids"]}),
            edge_index=MappingProxyType({k: z[f"ei__{'__'.join(k)}"] for k in keys}),
            edge_attr=MappingProxyType({k: z[f"ea__{'__'.join(k)}"] for k in keys}),
            global_feature_names=tuple(meta["global_feature_names"]),
            global_x=z["global_x"],
        )


# --------------------------------------------------------------------------- helpers

def _panel_to_array(panel, weeks: np.ndarray, node_ids: tuple[str, ...]):
    names = tuple(c for c in panel.columns if c not in ("week", "node_id"))
    indexed = panel.set_index(["week", "node_id"])
    full = indexed.reindex(
        [(int(w), nid) for w in weeks for nid in node_ids])[list(names)].to_numpy(np.float32)
    if not np.isfinite(full).all():
        raise ValueError("panel has missing or non-finite values; check the ETL output")
    return full.reshape(len(weeks), len(node_ids), len(names)), names


def _edge_arrays(graph: StaticGraph, schema: NetworkSchema, add_reverse: bool):
    edge_index: dict[EdgeKey, np.ndarray] = {}
    edge_attr: dict[EdgeKey, np.ndarray] = {}
    for rel, e in graph.edges.items():
        fwd = np.vstack([e.src, e.dst]).astype(np.int64)
        attr = e.attr.reshape(-1, 1).astype(np.float32)
        edge_index[(e.src_type, rel, e.dst_type)] = fwd
        edge_attr[(e.src_type, rel, e.dst_type)] = attr
        if add_reverse:
            rev_key = (e.dst_type, schema.relations[rel].reverse, e.src_type)
            edge_index[rev_key] = fwd[::-1].copy()
            edge_attr[rev_key] = attr.copy()
    return edge_index, edge_attr
