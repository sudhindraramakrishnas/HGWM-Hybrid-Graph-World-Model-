"""Encoder + MLP operator heads as one trainable model (Phase 5R).

z for a product comes from the encoder's NS (SKU) nodes of the state graph at the close
of week k-1; the heads add that week's step features. `encoder=None` is the
features-only ablation (z = 0), used to show what the trained encoder adds.
`context=True` (Phase 6E test E) joins each item's z with the z of its line (made items)
or of its supplier (bought items): heads then read 2 x latent numbers.

Saved as a plain state_dict (`torch.load(weights_only=True)`) plus a JSON description,
so loading never executes stored code.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from hgwm.encoder.config import EncoderConfig
from hgwm.encoder.dataset import GraphBank
from hgwm.encoder.gnn import GraphEncoder
from hgwm.graph.schema import NS, RES, SUP
from hgwm.operators.heads import MLPOperators

WEIGHTS_FILE, META_FILE = "model.pt", "model.json"


def _membership(index: Tensor, n_rows: int, n_cols: int, flip: bool = False) -> Tensor:
    """Row-normalised [n_rows, n_cols] matrix from edges (row = item)."""
    rows, cols = (index[1], index[0]) if flip else (index[0], index[1])
    m = torch.zeros(n_rows, n_cols)
    m[rows, cols] = 1.0
    return m / m.sum(-1, keepdim=True).clamp_min(1.0)


def item_context(z: dict[str, Tensor], edge_index, b: int) -> Tensor:
    """[B, N, 2L]: each item's z joined with its line's z (via ns-consumes-res) or its supplier's
    z (via sup-supplies-ns); 0 where an item has neither. `edge_index` = one graph's edges."""
    zn = z[NS].reshape(b, -1, z[NS].shape[-1])
    n = zn.shape[1]
    ctx = torch.zeros_like(zn)
    for (src, rel, dst), idx in edge_index.items():
        if (src, rel, dst) == (NS, "consumes", RES):
            zr = z[RES].reshape(b, -1, zn.shape[-1])
            ctx = ctx + torch.einsum("nr,brl->bnl", _membership(idx, n, zr.shape[1]).to(zr.dtype), zr)
        elif (src, rel, dst) == (SUP, "supplies", NS):
            zs = z[SUP].reshape(b, -1, zn.shape[-1])
            ctx = ctx + torch.einsum("ns,bsl->bnl", _membership(idx, n, zs.shape[1], flip=True).to(zs.dtype), zs)
    return torch.cat([zn, ctx], dim=-1)


class OperatorModel(nn.Module):
    def __init__(self, encoder: GraphEncoder | None, heads: MLPOperators, context: bool = False):
        super().__init__()
        want = (2 if context else 1) * encoder.cfg.latent_dim if encoder is not None else heads.latent_dim
        if want != heads.latent_dim:
            raise ValueError(f"encoder latent {want} (context={context}) != heads latent {heads.latent_dim}")
        self.encoder = encoder
        self.heads = heads
        self.context = context

    def latent(self, z: dict[str, Tensor], edge_index, b: int) -> Tensor:
        """Encoder output (all node types) -> what the heads read per item [B, N, heads latent]."""
        if self.context:
            return item_context(z, edge_index, b)
        return z[NS].reshape(b, -1, z[NS].shape[-1])

    @property
    def uses_encoder(self) -> bool:
        return self.encoder is not None

    def encode(self, bank: GraphBank, rows: Tensor) -> Tensor:
        """z for every SKU node of each graph row: [B, N, latent]."""
        b, n = len(rows), bank.x[NS].shape[1]
        if self.encoder is None:
            return torch.zeros(b, n, self.heads.latent_dim)
        x, edges, g, batch = bank.batch(rows)
        return self.latent(self.encoder(x, edges, g, batch), bank.edge_index, b)


def build_operator_model(in_dims: dict[str, int], edge_types: list, global_dim: int,
                         encoder_cfg: EncoderConfig | None, hidden: int, dropout: float,
                         feature_set: str = "full", context: bool = False) -> OperatorModel:
    """`encoder_cfg=None` builds the features-only ablation (latent size 32, all zeros)."""
    encoder = GraphEncoder(in_dims, edge_types, global_dim, encoder_cfg) if encoder_cfg is not None else None
    latent = encoder_cfg.latent_dim * (2 if context else 1) if encoder_cfg is not None else 32
    return OperatorModel(encoder, MLPOperators(latent, hidden, dropout, feature_set),
                         context=context and encoder is not None)


def save_operator_model(model: OperatorModel, out_dir: str | Path, spec: dict) -> None:
    """`spec` = the build_operator_model arguments (JSON-able) plus any notes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / WEIGHTS_FILE)
    (out / META_FILE).write_text(json.dumps(spec, indent=2), encoding="utf-8")


def load_operator_model(out_dir: str | Path) -> tuple[OperatorModel, dict]:
    out = Path(out_dir)
    spec = json.loads((out / META_FILE).read_text(encoding="utf-8"))
    if spec.get("kind") == "world":                       # Phase 6F world encoder
        from hgwm.encoder.world import WorldConfig, build_world_model
        model = build_world_model(spec["in_dims"], spec["n_nodes"], [tuple(e) for e in spec["edge_types"]],
                                  spec["global_dim"], spec["cond_dims"], WorldConfig(**spec["world"]))
        model.load_state_dict(torch.load(out / WEIGHTS_FILE, weights_only=True))
        return model.eval(), spec
    cfg = EncoderConfig(**spec["encoder"]) if spec.get("encoder") is not None else None
    model = build_operator_model(spec["in_dims"], [tuple(e) for e in spec["edge_types"]], spec["global_dim"],
                                 cfg, spec["hidden"], spec["dropout"], spec.get("feature_set", "full"),
                                 spec.get("context", False))
    model.load_state_dict(torch.load(out / WEIGHTS_FILE, weights_only=True))
    return model.eval(), spec
