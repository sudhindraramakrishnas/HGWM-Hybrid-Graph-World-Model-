"""Phase 2 example weeks -> scaled PyG HeteroData graphs for the encoder.

Graph for example k = the state at the close of week k-1 (scaled), the static edges,
and the graph-level series as `global_x` [1, G]. Splits are temporal; whether a
training loader shuffles WITHIN the train weeks is the trainer's choice (Phase 7).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from hgwm.data.feature_roles import GLOBAL
from hgwm.data.splits import SplitConfig
from hgwm.data.triples import TrainingTriples
from hgwm.encoder.normalize import FeatureScaler
from hgwm.graph.snapshots import EdgeKey, GraphTensors


def state_graph(tensors: GraphTensors, scaler: FeatureScaler, week: int) -> HeteroData:
    """The scaled state at the close of `week` as one heterogeneous graph."""
    pos = tensors.week_position(week)
    data = HeteroData()
    for node_type, arr in tensors.x.items():
        data[node_type].x = torch.from_numpy(scaler.transform(node_type, arr[pos]))
    for key, index in tensors.edge_index.items():
        data[key].edge_index = torch.from_numpy(np.ascontiguousarray(index))
    data.global_x = torch.from_numpy(scaler.transform(GLOBAL, tensors.global_x[pos])).unsqueeze(0)
    data.state_week = torch.tensor([week])
    return data


def example_graphs(tensors: GraphTensors, scaler: FeatureScaler, example_weeks: Iterable[int]) -> list[HeteroData]:
    graphs = []
    for k in example_weeks:
        g = state_graph(tensors, scaler, k - 1)
        g.example_week = torch.tensor([k])
        graphs.append(g)
    return graphs


def split_weeks(triples: TrainingTriples, cfg: SplitConfig, split: str) -> list[int]:
    return [k for k in triples.example_weeks if cfg.split_of(k) == split]


def loader(graphs: Sequence[HeteroData], batch_size: int = 32, shuffle: bool = False,
           seed: int | None = None) -> DataLoader:
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(list(graphs), batch_size=batch_size, shuffle=shuffle, generator=gen)


# --------------------------------------------------------------------------- fast batching (Phase 5R)

@dataclass(frozen=True)
class GraphBank:
    """Every week's scaled state of several datasets of ONE network, held as dense tensors.

    All datasets share nodes and edges, so a batch of graphs is just indexed rows plus
    offset copies of one edge list (much faster than collating HeteroData objects).
    Row of (dataset d, state week w) = d * T + position of w.
    """
    names: tuple[str, ...]
    weeks: np.ndarray                           # [T] state weeks, shared by all datasets
    x: dict[str, torch.Tensor]                  # node type -> [D*T, n_t, F] float32
    global_x: torch.Tensor                      # [D*T, G]
    edge_index: dict[EdgeKey, torch.Tensor]     # one graph's edges [2, E]
    # Phase 6F world encoder (optional): edge weights, week-k conditions and the encoder's own targets
    edge_weight: dict[EdgeKey, torch.Tensor] | None = None   # one graph's [E] weights (BOM qty / max)
    cond: dict[str, torch.Tensor] | None = None              # node type -> [D*T, n_t, C] scaled
    cond_global: torch.Tensor | None = None                  # [D*T, G] scaled
    aux: dict[str, torch.Tensor] | None = None               # node type -> [D*T, n_t, A], NaN = none
    phys: torch.Tensor | None = None                         # [D*T, n_ns, 4] fixed rationing arithmetic
    outlook: object | None = None                            # Phase 6G: hgwm.encoder.outlook_heads.OutlookBank

    @property
    def n_graphs(self) -> int:
        return int(self.global_x.shape[0])

    def row(self, dataset: int, state_week: int) -> int:
        pos = np.flatnonzero(self.weeks == state_week)
        if pos.size == 0 or not 0 <= dataset < len(self.names):
            raise KeyError(f"no graph for dataset {dataset}, state week {state_week}")
        return dataset * len(self.weeks) + int(pos[0])

    def rows(self, dataset: np.ndarray, state_week: np.ndarray) -> np.ndarray:
        """Vectorised `row` (state weeks must exist)."""
        pos = np.searchsorted(self.weeks, state_week)
        if (pos >= len(self.weeks)).any() or (self.weeks[np.minimum(pos, len(self.weeks) - 1)] != state_week).any():
            raise KeyError("some state weeks are not in the bank")
        return np.asarray(dataset) * len(self.weeks) + pos

    def batch(self, rows: torch.Tensor):
        """(x_dict, edge_index_dict, global_x, batch_dict) for GraphEncoder.forward."""
        rows = torch.as_tensor(rows, dtype=torch.long)
        return stack_graphs({t: v[rows] for t, v in self.x.items()}, self.global_x[rows], self.edge_index)


def stack_graphs(x: Mapping[str, torch.Tensor], global_x: torch.Tensor,
                 edge_index: Mapping[EdgeKey, torch.Tensor]):
    """B graphs of one network, x[type] [B, n_t, F] and global_x [B, G] -> one batched graph:
    (x_dict, edge_index_dict, global_x, batch_dict) for GraphEncoder.forward."""
    b = int(global_x.shape[0])
    n = {t: v.shape[1] for t, v in x.items()}
    flat = {t: v.reshape(b * v.shape[1], v.shape[2]) for t, v in x.items()}
    batch = {t: torch.arange(b).repeat_interleave(n[t]) for t in x}
    edges = {}
    off = torch.arange(b)
    for (src, rel, dst), idx in edge_index.items():
        s = (idx[0].unsqueeze(0) + (off * n[src]).unsqueeze(1)).reshape(-1)
        d = (idx[1].unsqueeze(0) + (off * n[dst]).unsqueeze(1)).reshape(-1)
        edges[(src, rel, dst)] = torch.stack([s, d])
    return flat, edges, global_x, batch


def build_graph_bank(tensors: Mapping[str, GraphTensors], scaler: FeatureScaler) -> GraphBank:
    names = tuple(tensors)
    if not names:
        raise ValueError("no datasets for the graph bank")
    first = tensors[names[0]]
    for name in names[1:]:
        t = tensors[name]
        same = (np.array_equal(t.weeks, first.weeks) and dict(t.node_ids) == dict(first.node_ids)
                and dict(t.feature_names) == dict(first.feature_names)
                and set(t.edge_index) == set(first.edge_index)
                and all(np.array_equal(t.edge_index[k], first.edge_index[k]) for k in first.edge_index))
        if not same:
            raise ValueError(f"{name} is not the same network / weeks as {names[0]}")
    x = {nt: torch.from_numpy(np.concatenate([scaler.transform(nt, tensors[n].x[nt]) for n in names]))
         for nt in first.x}
    g = torch.from_numpy(np.concatenate([scaler.transform(GLOBAL, tensors[n].global_x) for n in names]))
    edges = {k: torch.from_numpy(np.ascontiguousarray(v)).long() for k, v in first.edge_index.items()}
    return GraphBank(names, np.asarray(first.weeks), x, g, edges)
