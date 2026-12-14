"""Phase 6G.3: outlook heads on h, supplier-to-supplier attention, and their losses and scores.

    h_t (stage 2 of the world encoder) ── items: h joined with line / supplier (as the operators)
                                        ── lines, suppliers: their own h
    one small head per (operator group, node type)  ->  the outlook columns (hgwm.operators.outlook)

Supplier-to-supplier attention (DG2): after stage 2, each supplier's h attends over every
supplier's h of the same week, so a common cause (a hidden sub-supplier feeding S1, S7 and S4)
can show in S7's outlook once S1's record moves, without the sub-supplier being in the graph.

Losses are relative to the history rule, as the operators' are: each column's loss / the rule's
loss on training rows, so 1.0 = no better than the rule. Kinds:
    share     MSE of sigmoid(output)            flag      BCE (scored by Brier)
    level     MSE                               quantile  pinball loss at QUANTILES
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from hgwm.operators.outlook import (
    OUTLOOK,
    OUTLOOK_TYPES,
    QUANTILES,
    SPLIT_ENDS,
    OutlookArrays,
    OutlookColumn,
    columns,
    horizon_mask,
    width,
)

FLAG_CLIP = 0.02          # the rule's 0/1 flags as probabilities, so its log loss stays finite
SHARE_CLIP = 1e-3


# --------------------------------------------------------------------------- bank

@dataclass(frozen=True)
class OutlookBank:
    target: dict[str, Tensor]                 # node type -> [D*T, n, C] float32; NaN = none
    base: dict[str, Tensor]                   # node type -> [D*T, n, C] the rule (NaN -> train mean)
    spread: dict[str, tuple[float, float]]    # quantile columns: train q10 / q90 of target - rule
    norm: dict[str, float]                    # column -> the rule's loss on training rows
    train_rows: Tensor                        # [D*T] bool: training datasets, train weeks


def outlook_bank(bank, arrays: Mapping[str, OutlookArrays], train_names, ends=SPLIT_ENDS):
    """GraphBank + outlook targets / rules for every dataset in bank.names (bank row order)."""
    from dataclasses import replace as _replace
    names, weeks = list(bank.names), np.asarray(bank.weeks)
    keep = horizon_mask(weeks, ends)
    train = np.concatenate([keep & (weeks + 1 <= ends[0]) & (n in set(train_names)) for n in names])
    target, base, spread, norm = {}, {}, {}, {}
    for t in OUTLOOK_TYPES:
        y = np.concatenate([np.where(keep[:, None, None], arrays[n].target[t], np.nan) for n in names])
        b = np.concatenate([arrays[n].base[t] for n in names])
        for j, col in enumerate(columns(t)):
            yt = y[train][..., j]
            fill = float(np.nanmean(yt)) if np.isfinite(yt).any() else 0.0
            b[..., j] = np.where(np.isfinite(b[..., j]), b[..., j], fill)
            if col.kind == "quantile":
                r = (yt - b[train][..., j])[np.isfinite(yt)]
                spread[col.name] = (float(np.quantile(r, QUANTILES[0])), float(np.quantile(r, QUANTILES[-1])))
        target[t], base[t] = torch.from_numpy(y.astype(np.float32)), torch.from_numpy(b.astype(np.float32))
    ob = OutlookBank(target, base, spread, {}, torch.from_numpy(train))
    for t in OUTLOOK_TYPES:
        for j, col in enumerate(columns(t)):
            y = ob.target[t][ob.train_rows][..., j].reshape(-1)
            ok = torch.isfinite(y)
            out = rule_output(col, ob.base[t][ob.train_rows][..., j].reshape(-1)[ok], ob.spread)
            norm[col.name] = max(float(column_loss(col, out, y[ok])), 1e-6) if ok.any() else 1.0
    return _replace(bank, outlook=OutlookBank(target, base, spread, norm, ob.train_rows))


# --------------------------------------------------------------------------- losses and scores

def column_loss(col: OutlookColumn, out: Tensor, y: Tensor) -> Tensor:
    """`out` [R, width] raw head output (logit / value / quantiles), `y` [R] targets (all finite)."""
    if col.kind == "share":
        return nn.functional.mse_loss(torch.sigmoid(out[:, 0]), y)
    if col.kind == "flag":
        return nn.functional.binary_cross_entropy_with_logits(out[:, 0], y)
    if col.kind == "level":
        return nn.functional.mse_loss(out[:, 0], y)
    q = torch.tensor(QUANTILES, dtype=out.dtype)
    err = y.unsqueeze(-1) - out
    return torch.maximum(q * err, (q - 1) * err).mean()


def rule_output(col: OutlookColumn, base: Tensor, spread: Mapping[str, tuple[float, float]]) -> Tensor:
    """The history rule in the heads' output form, so it is scored by the same functions."""
    if col.kind == "share":
        return torch.logit(base.clamp(SHARE_CLIP, 1 - SHARE_CLIP)).unsqueeze(-1)
    if col.kind == "flag":
        return torch.logit(base.clamp(FLAG_CLIP, 1 - FLAG_CLIP)).unsqueeze(-1)
    if col.kind == "level":
        return base.unsqueeze(-1)
    lo, hi = spread[col.name]
    return torch.stack([base + lo, base, base + hi], dim=-1)


def point(col: OutlookColumn, out: Tensor) -> Tensor:
    """The point forecast: probability for share / flag, value for level, median for quantile."""
    if col.kind in ("share", "flag"):
        return torch.sigmoid(out[:, 0])
    return out[:, 1] if col.kind == "quantile" else out[:, 0]


def score(col: OutlookColumn, out: Tensor, y: Tensor) -> dict[str, float]:
    """Error measures of one column (rows with a target only)."""
    p = point(col, out)
    res = {"n": len(y), "loss": float(column_loss(col, out, y)), "mae": float((p - y).abs().mean()),
           "mean_pred": float(p.mean()), "mean_actual": float(y.mean())}
    if col.kind == "flag":
        res["brier"] = float(((p - y) ** 2).mean())
    if col.kind == "quantile":
        res["coverage_80"] = float(((y >= out[:, 0]) & (y <= out[:, -1])).float().mean())
    return res


# --------------------------------------------------------------------------- modules

class SupplierAttention(nn.Module):
    """Each supplier's h attends over all suppliers' h of the same week (residual + LayerNorm)."""

    def __init__(self, dim: int, dropout: float, heads: int = 1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.last_weights: Tensor | None = None

    def forward(self, h: Tensor, b: int) -> Tensor:
        x = h.reshape(b, -1, h.shape[-1])
        a, w = self.attn(x, x, x, need_weights=True)
        self.last_weights = w.detach()
        return self.norm(x + a).reshape(-1, h.shape[-1])


def head_groups() -> list[tuple[str, str]]:
    return sorted({(c.group, c.node_type) for c in OUTLOOK})


class OutlookHeads(nn.Module):
    """One small MLP per (operator group, node type); outputs every outlook column of that group."""

    def __init__(self, in_dims: Mapping[str, int], hidden: int, dropout: float):
        super().__init__()
        self.cols = {f"{g}_{t}": [c for c in columns(t) if c.group == g] for g, t in head_groups()}
        self.norm = nn.ModuleDict({t: nn.LayerNorm(in_dims[t]) for t in OUTLOOK_TYPES})
        self.heads = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(in_dims[key.split("_", 1)[1]], hidden), nn.GELU(), nn.Dropout(dropout),
                               nn.Linear(hidden, sum(width(c) for c in cols)))
            for key, cols in self.cols.items()})

    def forward(self, feats: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """feats: node type -> [B*n_t, d_t]. Returns column name -> [B*n_t, width]."""
        normed = {t: self.norm[t](x) for t, x in feats.items()}
        out = {}
        for key, cols in self.cols.items():
            y = self.heads[key](normed[key.split("_", 1)[1]])
            start = 0
            for c in cols:
                out[c.name] = y[:, start:start + width(c)]
                start += width(c)
        return out


def outlook_loss(outputs: Mapping[str, Tensor], bank, rows: Tensor) -> Tensor:
    """Mean over columns of (column loss / the rule's training loss) on graph rows `rows`."""
    ob = bank.outlook
    parts = []
    for t in OUTLOOK_TYPES:
        y_all = ob.target[t][rows].reshape(-1, len(columns(t)))
        for j, col in enumerate(columns(t)):
            y = y_all[:, j]
            ok = torch.isfinite(y)
            if ok.any():
                parts.append(column_loss(col, outputs[col.name][ok], y[ok]) / ob.norm[col.name])
    return torch.stack(parts).mean() if parts else torch.zeros(())


@torch.no_grad()
def predict_outlook(model, bank, rows, chunk: int = 512) -> dict[str, np.ndarray]:
    """Column -> [len(rows), n_t, width] raw outputs (eval mode)."""
    model.eval()
    rows = torch.as_tensor(rows, dtype=torch.long)
    parts: dict[str, list[np.ndarray]] = {c.name: [] for c in OUTLOOK}
    n = {t: bank.outlook.target[t].shape[1] for t in OUTLOOK_TYPES}
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        model.encode(bank, r)
        outs = model.outlook_outputs()
        for c in OUTLOOK:
            parts[c.name].append(outs[c.name].reshape(len(r), n[c.node_type], width(c)).numpy())
    return {k: np.concatenate(v) for k, v in parts.items()}
