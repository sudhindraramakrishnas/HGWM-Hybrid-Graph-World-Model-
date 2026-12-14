"""L2 graph encoder: one latent vector z(v) per node. [DOC §4.3]

R-GCN (default), exactly the paper's layer:
    h_v' = sigma( W_0 h_v + sum_r  mean_{u in N_r(v)}  W_r h_u )
with a separate W_r per relation (8: four relations and their reverses) and a W_0 per
node type, followed by LayerNorm and dropout. Node types have different input widths,
so each gets its own input projection; graph-level series (prices, freight, fuel) are
broadcast to every node's input. HGT is available behind `kind: hgt` for comparison.

Compact options (EncoderConfig): `num_bases` B > 0 writes each W_r as a mixture of B
shared matrices (basis decomposition, Schlichtkrull et al. 2018); `shared_root` uses
one W_0 for all node types; `output_layer: false` takes the last layer's output as z.

The encoder has no loss of its own: Phases 5-7 train it through the operators.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch_geometric.nn import HGTConv
from torch_geometric.utils import scatter

from hgwm.encoder.config import EncoderConfig
from hgwm.graph.snapshots import GraphTensors

EdgeKey = tuple[str, str, str]


def _key(edge_type: EdgeKey) -> str:
    return "__".join(edge_type)


class RGCNLayer(nn.Module):
    def __init__(self, node_types: Sequence[str], edge_types: Sequence[EdgeKey], dim: int, dropout: float,
                 num_bases: int = 0, shared_root: bool = False):
        super().__init__()
        self.edge_keys = tuple(_key(e) for e in edge_types)
        if shared_root:
            shared = nn.Linear(dim, dim)
            self.root = nn.ModuleDict({t: shared for t in node_types})                 # one W_0
        else:
            self.root = nn.ModuleDict({t: nn.Linear(dim, dim) for t in node_types})    # W_0 per type
        self.num_bases = num_bases
        if num_bases:
            bound = 1.0 / dim ** 0.5
            self.bases = nn.Parameter(torch.empty(num_bases, dim, dim).uniform_(-bound, bound))
            self.coef = nn.Parameter(torch.empty(len(edge_types), num_bases).uniform_(-1.0, 1.0))
        else:
            self.rel = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in self.edge_keys})  # W_r
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.dropout = nn.Dropout(dropout)

    def _relation(self, edge_type: EdgeKey, x: Tensor) -> Tensor:
        if not self.num_bases:
            return self.rel[_key(edge_type)](x)
        weight = torch.einsum("b,bij->ij", self.coef[self.edge_keys.index(_key(edge_type))], self.bases)
        return x @ weight.T

    def forward(self, h: Mapping[str, Tensor], edge_index: Mapping[EdgeKey, Tensor]) -> dict[str, Tensor]:
        out = {t: self.root[t](x) for t, x in h.items()}
        for edge_type, index in edge_index.items():
            src, _, dst = edge_type
            messages = self._relation(edge_type, h[src])[index[0]]
            out[dst] = out[dst] + scatter(messages, index[1], dim=0, dim_size=h[dst].shape[0], reduce="mean")
        return {t: self.dropout(self.norm[t](torch.relu(x))) for t, x in out.items()}


class HGTLayer(nn.Module):
    def __init__(self, node_types: Sequence[str], edge_types: Sequence[EdgeKey], dim: int, heads: int,
                 dropout: float):
        super().__init__()
        self.conv = HGTConv(dim, dim, metadata=(list(node_types), list(edge_types)), heads=heads)
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Mapping[str, Tensor], edge_index: Mapping[EdgeKey, Tensor]) -> dict[str, Tensor]:
        out = self.conv(dict(h), dict(edge_index))
        return {t: self.dropout(self.norm[t](torch.relu(out[t]) + h[t])) for t in h}


class GraphEncoder(nn.Module):
    def __init__(self, in_dims: Mapping[str, int], edge_types: Sequence[EdgeKey], global_dim: int,
                 cfg: EncoderConfig = EncoderConfig()):
        super().__init__()
        self.cfg = cfg
        self.node_types = tuple(sorted(in_dims))
        self.edge_types = tuple(edge_types)
        self.global_dim = global_dim if cfg.use_global else 0
        h = cfg.hidden_dim
        self.proj = nn.ModuleDict({t: nn.Linear(in_dims[t] + self.global_dim, h) for t in self.node_types})
        if cfg.kind == "rgcn":
            self.layers = nn.ModuleList(RGCNLayer(self.node_types, self.edge_types, h, cfg.dropout,
                                                  cfg.num_bases, cfg.shared_root) for _ in range(cfg.layers))
        else:
            self.layers = nn.ModuleList(HGTLayer(self.node_types, self.edge_types, h, cfg.hgt_heads, cfg.dropout)
                                        for _ in range(cfg.layers))
        self.head = (nn.ModuleDict({t: nn.Linear(h, cfg.latent_dim) for t in self.node_types})
                     if cfg.output_layer else None)

    def forward(self, x: Mapping[str, Tensor], edge_index: Mapping[EdgeKey, Tensor],
                global_x: Tensor | None = None, batch: Mapping[str, Tensor] | None = None) -> dict[str, Tensor]:
        missing = set(self.node_types) - set(x)
        if missing:
            raise ValueError(f"encoder input is missing node types {sorted(missing)}")
        h = {t: self.proj[t](self._with_global(t, x[t], global_x, batch)) for t in self.node_types}
        edges = {e: i for e, i in edge_index.items() if e in self.edge_types}
        for layer in self.layers:
            h = layer(h, edges)
        if self.head is None:
            return {t: h[t] for t in self.node_types}
        return {t: self.head[t](h[t]) for t in self.node_types}

    def encode(self, data) -> dict[str, Tensor]:
        """Encode a HeteroData graph or a PyG batch of them."""
        batch = {t: data[t].batch for t in self.node_types if "batch" in data[t]} or None
        return self(data.x_dict, data.edge_index_dict, getattr(data, "global_x", None), batch)

    def _with_global(self, node_type: str, x: Tensor, global_x: Tensor | None,
                     batch: Mapping[str, Tensor] | None) -> Tensor:
        if not self.global_dim:
            return x
        if global_x is None:
            raise ValueError("this encoder uses global features; pass global_x")
        g = global_x.reshape(-1, self.global_dim)
        rows = batch[node_type] if batch is not None else torch.zeros(len(x), dtype=torch.long)
        return torch.cat([x, g[rows]], dim=-1)


def build_encoder(tensors: GraphTensors, cfg: EncoderConfig = EncoderConfig()) -> GraphEncoder:
    """Encoder sized from the data: input widths per node type and the edge types present."""
    return GraphEncoder({t: len(n) for t, n in tensors.feature_names.items()},
                        list(tensors.edge_index), len(tensors.global_feature_names), cfg)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
