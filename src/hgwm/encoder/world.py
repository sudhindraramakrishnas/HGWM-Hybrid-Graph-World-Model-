"""Phase 6F.3: the world encoder — rich z_t, conditioned on this week's plan.

    stage 1  MemoryEncoder    state at the close of week t (+ plans in force, decisions, 8 weeks
                              of history; hgwm.encoder.rich_state)              -> z_t, every node
    stage 2  ConditionLayer   z_t + week t+1 plan and known exogenous values
                              (hgwm.operators.conditions), spread over the graph -> h_t
    stage 3  operator heads   h_t (item joined with its line / supplier) + the item's own
                              action and exogenous (spec inputs)                  -> real units

Message passing (MultiAggLayer), per relation r:
    m_uv = W_r h_u ;  agg_v = C_r [ sum_u w_uv m_uv ,  mean_u m_uv ,  max_u m_uv ]
    h_v' = h_v + dropout(LayerNorm(relu(W_0 h_v + sum_r agg_v)))          (residual)
w_uv = bill-of-materials quantity / its largest value (1 on other relations), so a parent's
demand on a part and a part's total use are sums the encoder can form; max sees the scarcest
input. Each node also gets a learnable identity vector (the network is fixed).
z_t also feeds small heads for the encoder's own targets (D1): next-week stock, shortfall,
binding material, line use and supplier lateness.

Hybrid stage 2 (option 1): a fixed layer computes the rationing arithmetic exactly — each made
item's proportional share, material cover, demand share on its scarcest part and capacity
cover, from the week's plans, stock and planned capacity (the same numbers model A reads). It
enters stage 2 as an item condition and goes to the operators next to h. The encoder learns only
what arithmetic cannot know: priorities, history, supplier risk, uncertainty. (A free-form
encoder trained on 3 seeds memorised the training weeks instead of learning this division.)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter

from hgwm.encoder.outlook_heads import OutlookHeads, SupplierAttention, outlook_loss
from hgwm.graph.schema import NS, RES, SUP
from hgwm.operators.conditions import AUX_COLUMNS, AUX_KIND
from hgwm.operators.heads import MLPOperators
from hgwm.operators.model import item_context

EdgeKey = tuple[str, str, str]
# The fixed rationing arithmetic (hgwm.operators.features.allocation_features), per made item,
# from week k's plans, the stock available in the week and the planned capacity. Exact and not
# learned: stage 2 and the operators read it next to h (option 1, approved 2026-11-22).
PHYSICS = ("proportional_share", "material_cover", "demand_share", "capacity_cover")
PHYSICS_CAP = 3.0                 # covers above 3 carry no extra information


@dataclass(frozen=True)
class WorldConfig:
    hidden: int = 16              # z_t and h_t width (C4; 32 overfit the delay head on 3 seeds)
    layers: int = 3               # stage-1 message-passing layers (C3)
    cond_layers: int = 2          # stage-2 layers
    dropout: float = 0.3
    node_identity: bool = True    # C6
    aux_weight: float = 0.3       # D1: weight of the encoder's own loss
    head_hidden: int = 32
    head_dropout: float = 0.3
    latent_dropout: float = 0.0   # dropout on h before the heads
    head_activation: str = "gelu"  # ReLU units in the heads died on the unnormalised h (6F diagnosis)
    outlook: bool = False          # 6G: outlook heads on h (hgwm.encoder.outlook_heads)
    outlook_weight: float = 1.0
    supplier_attention: bool = False   # 6G (DG2): suppliers attend over all suppliers after stage 2

    def to_dict(self) -> dict:
        return asdict(self)


def _key(e: EdgeKey) -> str:
    return "__".join(e)


class MultiAggLayer(nn.Module):
    def __init__(self, node_types: Sequence[str], edge_types: Sequence[EdgeKey], dim: int, dropout: float):
        super().__init__()
        self.root = nn.ModuleDict({t: nn.Linear(dim, dim) for t in node_types})
        self.rel = nn.ModuleDict({_key(e): nn.Linear(dim, dim, bias=False) for e in edge_types})
        self.combine = nn.ModuleDict({_key(e): nn.Linear(3 * dim, dim, bias=False) for e in edge_types})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dim) for t in node_types})
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Mapping[str, Tensor], edges: Mapping[EdgeKey, Tensor],
                weights: Mapping[EdgeKey, Tensor]) -> dict[str, Tensor]:
        out = {t: self.root[t](x) for t, x in h.items()}
        for e, idx in edges.items():
            src, _, dst = e
            n = h[dst].shape[0]
            m = self.rel[_key(e)](h[src])[idx[0]]
            w = weights[e].unsqueeze(-1).to(m.dtype)
            agg = torch.cat([scatter(m * w, idx[1], dim=0, dim_size=n, reduce="sum"),
                             scatter(m, idx[1], dim=0, dim_size=n, reduce="mean"),
                             scatter(m, idx[1], dim=0, dim_size=n, reduce="max")], dim=-1)
            out[dst] = out[dst] + self.combine[_key(e)](agg)
        return {t: h[t] + self.dropout(self.norm[t](torch.relu(x))) for t, x in out.items()}


class MemoryEncoder(nn.Module):
    """Stage 1: z_t for every node from the rich state graph."""

    def __init__(self, in_dims: Mapping[str, int], n_nodes: Mapping[str, int], edge_types: Sequence[EdgeKey],
                 global_dim: int, cfg: WorldConfig):
        super().__init__()
        self.node_types = tuple(sorted(in_dims))
        self.global_dim = global_dim
        self.proj = nn.ModuleDict({t: nn.Linear(in_dims[t] + global_dim, cfg.hidden) for t in self.node_types})
        self.identity = (nn.ParameterDict({t: nn.Parameter(torch.zeros(n_nodes[t], cfg.hidden))
                                           for t in self.node_types}) if cfg.node_identity else None)
        self.layers = nn.ModuleList(MultiAggLayer(self.node_types, edge_types, cfg.hidden, cfg.dropout)
                                    for _ in range(cfg.layers))

    def forward(self, x, edges, weights, global_x, batch, b: int) -> dict[str, Tensor]:
        h = {}
        for t in self.node_types:
            inp = torch.cat([x[t], global_x[batch[t]]], dim=-1) if self.global_dim else x[t]
            h[t] = self.proj[t](inp)
            if self.identity is not None:
                h[t] = h[t] + self.identity[t].repeat(b, 1)
        for layer in self.layers:
            h = layer(h, edges, weights)
        return h


class ConditionLayer(nn.Module):
    """Stage 2: z_t + week-k plan and known exogenous values -> h_t, spread over the graph."""

    def __init__(self, cond_dims: Mapping[str, int], node_types: Sequence[str], edge_types: Sequence[EdgeKey],
                 global_dim: int, cfg: WorldConfig):
        super().__init__()
        self.cond_dims = dict(cond_dims)
        self.global_dim = global_dim
        self.proj = nn.ModuleDict({t: nn.Linear(cfg.hidden + cond_dims.get(t, 0) + global_dim, cfg.hidden)
                                   for t in node_types})
        self.layers = nn.ModuleList(MultiAggLayer(node_types, edge_types, cfg.hidden, cfg.dropout)
                                    for _ in range(cfg.cond_layers))

    def forward(self, z, cond, cond_global, edges, weights, batch) -> dict[str, Tensor]:
        h = {}
        for t, zt in z.items():
            parts = [zt]
            if self.cond_dims.get(t):
                parts.append(cond[t])
            if self.global_dim:
                parts.append(cond_global[batch[t]])
            h[t] = zt + self.proj[t](torch.cat(parts, dim=-1))
        for layer in self.layers:
            h = layer(h, edges, weights)
        return h


class WorldOperatorModel(nn.Module):
    """Stages 1-3 as one trainable model; drop-in for OperatorModel in hgwm.operators.train."""

    def __init__(self, memory: MemoryEncoder, condition: ConditionLayer, heads: MLPOperators, cfg: WorldConfig):
        super().__init__()
        self.memory, self.condition, self.heads, self.cfg = memory, condition, heads, cfg
        self.latent_norm = nn.LayerNorm(2 * cfg.hidden)     # heads see h at unit scale
        self.latent_drop = nn.Dropout(cfg.latent_dropout)
        self.aux_heads = nn.ModuleDict({t: nn.Linear(cfg.hidden, len(cols)) for t, cols in AUX_COLUMNS.items()
                                        if t in memory.node_types})
        self.aux_weight = cfg.aux_weight
        self.sup_attention = (SupplierAttention(cfg.hidden, cfg.dropout)
                              if cfg.supplier_attention and SUP in memory.node_types else None)
        self.outlook = (OutlookHeads({NS: 2 * cfg.hidden, RES: cfg.hidden, SUP: cfg.hidden}, cfg.head_hidden,
                                     cfg.head_dropout) if cfg.outlook else None)
        self._last: tuple[Tensor, dict[str, Tensor]] | None = None
        self._latent: Tensor | None = None
        self._h: dict[str, Tensor] | None = None
        self._item_h: Tensor | None = None

    @property
    def encoder(self) -> MemoryEncoder:          # for parameter counts and reports
        return self.memory

    @property
    def uses_encoder(self) -> bool:
        return True

    def stage_one(self, bank, rows: Tensor):
        rows = torch.as_tensor(rows, dtype=torch.long)
        b = len(rows)
        x, edges, g, batch = bank.batch(rows)
        weights = {e: bank.edge_weight[e].repeat(b) for e in edges}
        return rows, b, edges, weights, batch, self.memory(x, edges, weights, g, batch, b)

    def encode(self, bank, rows: Tensor) -> Tensor:
        """[B, N, 2 x hidden + 4]: each item's h joined with its line's (made) or supplier's (bought) h,
        normalised, plus the fixed arithmetic (PHYSICS; 0 for bought items)."""
        rows, b, edges, weights, batch, z = self.stage_one(bank, rows)
        self._last = (rows, z)
        phys = bank.phys[rows]                                           # [B, N, 4] fixed arithmetic
        cond = {t: v[rows].reshape(-1, v.shape[-1]) for t, v in bank.cond.items()}
        cond[NS] = torch.cat([cond[NS], phys.reshape(-1, phys.shape[-1])], dim=-1)
        h = self.condition(z, cond, bank.cond_global[rows], edges, weights, batch)
        if self.sup_attention is not None:
            h = {**h, SUP: self.sup_attention(h[SUP], b)}
        item_h = self.latent_norm(item_context(h, bank.edge_index, b))
        self._h, self._item_h = h, item_h
        self._latent = torch.cat([self.latent_drop(item_h), phys], dim=-1)
        return self._latent

    def outlook_outputs(self) -> dict[str, Tensor]:
        """6G: outlook head outputs (column -> [B*n_t, width]) for the last encoded batch."""
        h = self._h
        feats = {NS: self._item_h.reshape(-1, self._item_h.shape[-1]), RES: h[RES], SUP: h[SUP]}
        return self.outlook(feats)

    def outlook_loss(self, bank) -> Tensor:
        """6G: rule-relative outlook loss on the last encoded batch."""
        return outlook_loss(self.outlook_outputs(), bank, self._last[0])

    def aux_loss(self, bank) -> Tensor:
        """Encoder's own loss on the last encoded batch: MSE on levels, BCE on flags (NaN skipped)."""
        rows, z = self._last
        total, count = z[NS].new_zeros(()), 0
        for t, head in self.aux_heads.items():
            target = bank.aux[t][rows].reshape(-1, len(AUX_COLUMNS[t]))
            pred = head(z[t])
            for j, col in enumerate(AUX_COLUMNS[t]):
                ok = ~torch.isnan(target[:, j])
                if not ok.any():
                    continue
                if AUX_KIND[col] == "flag":
                    total = total + nn.functional.binary_cross_entropy_with_logits(pred[ok, j], target[ok, j])
                else:
                    total = total + nn.functional.mse_loss(pred[ok, j], target[ok, j])
                count += 1
        return total / max(count, 1)


def build_world_model(in_dims: Mapping[str, int], n_nodes: Mapping[str, int], edge_types: Sequence[EdgeKey],
                      global_dim: int, cond_dims: Mapping[str, int], cfg: WorldConfig = WorldConfig()
                      ) -> WorldOperatorModel:
    memory = MemoryEncoder(in_dims, n_nodes, edge_types, global_dim, cfg)
    dims = dict(cond_dims)
    dims[NS] = dims.get(NS, 0) + len(PHYSICS)                 # the fixed arithmetic joins the item conditions
    condition = ConditionLayer(dims, memory.node_types, edge_types, global_dim, cfg)
    heads = MLPOperators(2 * cfg.hidden + len(PHYSICS), cfg.head_hidden, cfg.head_dropout, feature_set="spec",
                         activation=cfg.head_activation)
    return WorldOperatorModel(memory, condition, heads, cfg)


def edge_weights(edge_attr: Mapping[EdgeKey, object]) -> dict[EdgeKey, Tensor]:
    """Per relation: attribute / its largest value (bill-of-materials qty; 1 elsewhere)."""
    out = {}
    for e, a in edge_attr.items():
        w = torch.as_tensor(a, dtype=torch.float32).reshape(-1)
        out[e] = w / w.max().clamp_min(1e-9)
    return out
