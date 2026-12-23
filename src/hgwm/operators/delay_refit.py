"""Retrain only the supplier-delay operator (lead-time head) of a trained copy.

User decision, 2026-12-21: an early delivery is not an error, so early orders are trained as "on
time"; every order counts once (no extra weight on late orders); training stops at the delay
operator's own best validation epoch, not at the best epoch of all operators together.

The encoder and the other operators keep their weights, so any change in a rollout comes from
this operator. The head also predicts the fill ratio (shared hidden layer), which is retrained too.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from hgwm.operators.heads import DELAY_CLASSES, LeadTimeHead
from hgwm.operators.train import RowSet, TrainConfig, TrainingData, _wl1

EARLY, ON_TIME = DELAY_CLASSES.index(-1), DELAY_CLASSES.index(0)
NEVER = -30.0            # logit bias of the early class: probability ~1e-13
MIN_GAIN = 1e-4


def late_only_class(delay_class: Tensor) -> Tensor:
    """Delay class with early counted as on time."""
    return delay_class.clamp_min(ON_TIME)


def merge_early(probs: np.ndarray) -> np.ndarray:
    """Class probabilities with the early share moved to on time (to score old and new alike)."""
    out = np.array(probs, dtype=float)
    out[..., ON_TIME] += out[..., EARLY]
    out[..., EARLY] = 0.0
    return out


@dataclass(frozen=True)
class RefitResult:
    model: nn.Module
    best_epoch: int
    history: list[dict]


@torch.no_grad()
def encode_rows(model, data: TrainingData, idx: Tensor, chunk: int = 256) -> Tensor:
    """The encoder's output for the lead-time rows `idx` (dropout off)."""
    model.eval()
    r = data.rows["lead_time"]
    graphs, slot = torch.unique(r.graph_row[idx], return_inverse=True)
    z = torch.cat([model.encode(data.bank, g) for g in graphs.split(chunk)])
    return z[slot, r.sku_pos[idx]]


def _new_head(old: LeadTimeHead, features: Tensor, activation: type[nn.Module]) -> LeadTimeHead:
    first, last, drop = old.net[0], old.net[-1], old.net[2]
    name = {nn.ReLU: "relu", nn.GELU: "gelu"}[activation]
    head = LeadTimeHead(old.latent_dim, features.shape[-1], first.out_features, drop.p, old.columns, name)
    assert last.out_features == len(DELAY_CLASSES) + 1
    head.set_normalization(features.numpy())
    return head


def _silence_early(head: LeadTimeHead) -> None:
    with torch.no_grad():
        head.net[-1].weight[EARLY] = 0.0
        head.net[-1].bias[EARLY] = NEVER


def _parts(head: LeadTimeHead, z: Tensor, r: RowSet, idx: Tensor) -> tuple[Tensor, Tensor]:
    """(delay cross-entropy, fill error); each order counts once in the delay part."""
    logits, fill = head.logits(z, r.features[idx])
    delay = nn.functional.cross_entropy(logits, late_only_class(r.delay_class[idx]))
    return delay, _wl1(torch.sigmoid(fill), r.target[idx], r.weight[idx])


def refit_delay(model, data: TrainingData, cfg: TrainConfig, seed: int = 0) -> RefitResult:
    """A copy of `model` with a freshly trained lead-time head; `model` itself is unchanged."""
    torch.manual_seed(seed)
    r = data.rows["lead_time"]
    tr, va = r.index("train"), r.index("validation")
    if not len(tr) or not len(va):
        raise ValueError("lead-time rows need both a train and a validation split")
    z_tr, z_va = encode_rows(model, data, tr), encode_rows(model, data, va)
    old = model.heads.lead_time
    head = _new_head(old, r.features[tr], type(old.net[1]))
    _silence_early(head)
    drop = getattr(getattr(model, "latent_drop", None), "p", 0.0)      # as in joint training: on h,
    keep_from = z_tr.shape[-1] - data.bank.phys.shape[-1] if drop else 0   # not on the fixed arithmetic
    fill_base = float(_wl1(torch.ones(len(tr)), r.target[tr], r.weight[tr])) or 1.0
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(1, cfg.max_epochs + 1):
        head.train()
        graphs = torch.unique(r.graph_row[tr])
        batch_of = torch.empty(int(graphs.max()) + 1, dtype=torch.long)
        batch_of[graphs[torch.randperm(len(graphs))]] = torch.arange(len(graphs)) // cfg.batch_graphs
        batch = batch_of[r.graph_row[tr]]
        for b in range(int(batch.max()) + 1):
            pos = torch.nonzero(batch == b).squeeze(-1)
            z = z_tr[pos]
            if drop:
                z = torch.cat([nn.functional.dropout(z[:, :keep_from], drop), z[:, keep_from:]], -1)
            delay, fill = _parts(head, z, r, tr[pos])
            opt.zero_grad()
            (delay + fill / fill_base).backward()
            nn.utils.clip_grad_norm_(head.parameters(), cfg.grad_clip)
            opt.step()
        _silence_early(head)
        head.eval()
        with torch.no_grad():
            (dt, ft), (dv, fv) = _parts(head, z_tr, r, tr), _parts(head, z_va, r, va)
        history.append({"epoch": epoch, "train_delay": float(dt), "val_delay": float(dv),
                        "train_fill": float(ft), "val_fill": float(fv)})
        if float(dv) < best - MIN_GAIN:
            best, best_epoch, best_state = float(dv), epoch, copy.deepcopy(head.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    if best_state is None:
        raise RuntimeError("the delay loss was never finite; nothing was trained")
    head.load_state_dict(best_state)
    # no deepcopy of the model: after a forward pass it holds cached tensors
    out = copy.copy(model)
    out._modules = {**model._modules, "heads": copy.deepcopy(model.heads)}
    out.heads.lead_time = head
    return RefitResult(out.eval(), best_epoch, history)
