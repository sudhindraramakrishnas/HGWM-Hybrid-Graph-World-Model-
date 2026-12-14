"""Phase 6F.4b: pre-train the world encoder on its own, then fine-tune with the operators.

Pre-training target (self-supervised, straight from the transactions): NEXT WEEK'S STATE. From
the state at the close of week w and week k = w+1's plan (stage 2 conditions), a small linear
decoder on h predicts every node's scaled state columns at the close of k (stock, backlog,
forecast, plans of record, line plans, supplier record, ...), plus the encoder's own side targets
(D1). History columns (hist_*, sum_*) are left out of the targets so the with-history and
snapshot-only variants learn the same task. Rows without a next week in the same dataset are
skipped. Training rows = the training datasets' train weeks; early stopping on their validation
weeks.

Fine-tuning (hgwm.operators.train, OperatorTrainConfig.encoder_lr_scale): the encoder's weights
start from the pre-trained ones; 0 = frozen (only the heads learn), 0.1 = encoder at a tenth of the
heads' learning rate.
"""
from __future__ import annotations

import copy
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from hgwm.data import feature_roles as fr

ENCODER_PARTS = ("memory", "condition", "sup_attention", "aux_heads")
TARGET_ROLES = (fr.STATE, fr.OUTCOME, fr.DERIVED)
HISTORY_PREFIXES = ("hist_", "sum_")


@dataclass(frozen=True)
class PretrainConfig:
    max_epochs: int = 150
    patience: int = 20
    lr: float = 3e-3
    weight_decay: float = 1e-3
    batch_graphs: int = 64
    aux_weight: float = 0.3
    grad_clip: float = 5.0


def encoder_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Parameters of the encoder part of a WorldOperatorModel (stages 1-2, attention, side heads)."""
    for part in ENCODER_PARTS:
        module = getattr(model, part, None)
        if module is not None:
            yield from module.parameters()


def target_columns(feature_names: Mapping[str, tuple[str, ...]]) -> dict[str, list[int]]:
    """Per node type: positions of the state columns that pre-training predicts one week ahead."""
    out = {}
    for t, cols in feature_names.items():
        keep = []
        for i, c in enumerate(cols):
            if c.startswith(HISTORY_PREFIXES):
                continue
            try:
                if fr.role(t, c) in TARGET_ROLES:
                    keep.append(i)
            except fr.FeatureRoleError:
                continue
        out[t] = keep
    return out


def next_state_targets(bank, columns: Mapping[str, list[int]]) -> tuple[dict[str, Tensor], Tensor]:
    """(node type -> [D*T, n, C] next week's scaled state columns, [D*T] bool has-next-week)."""
    T = len(bank.weeks)
    has_next = torch.tensor([(r % T) < T - 1 for r in range(bank.n_graphs)])
    targets = {}
    for t, idx in columns.items():
        x = bank.x[t][..., idx]
        nxt = torch.full_like(x, float("nan"))
        nxt[:-1] = x[1:]
        nxt[~has_next] = float("nan")
        targets[t] = nxt
    return targets, has_next


class NextStateDecoder(nn.Module):
    def __init__(self, hidden: int, columns: Mapping[str, list[int]]):
        super().__init__()
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, len(c)) for t, c in columns.items() if c})

    def forward(self, h: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {t: head(h[t]) for t, head in self.heads.items()}


def _loss(model, decoder: NextStateDecoder, bank, targets, rows: Tensor, aux_weight: float) -> Tensor:
    model.encode(bank, rows)
    pred = decoder(model._h)
    parts = []
    for t, p in pred.items():
        y = targets[t][rows].reshape(-1, p.shape[-1])
        ok = torch.isfinite(y)
        if ok.any():
            parts.append(((p - torch.nan_to_num(y)) ** 2)[ok].mean())
    loss = torch.stack(parts).mean()
    if aux_weight and bank.aux is not None:
        loss = loss + aux_weight * model.aux_loss(bank)
    return loss


def pretrain_encoder(model, bank, feature_names, train_rows: Tensor, val_rows: Tensor,
                     cfg: PretrainConfig = PretrainConfig(), seed: int = 0, log=None) -> dict:
    """Train the encoder parts of `model` (in place) to predict next week's state. Returns a summary."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    cols = target_columns(feature_names)
    targets, has_next = next_state_targets(bank, cols)
    train_rows, val_rows = train_rows[has_next[train_rows]], val_rows[has_next[val_rows]]
    decoder = NextStateDecoder(model.cfg.hidden, cols)
    params = list(encoder_parameters(model)) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, best_epoch, history, t0 = float("inf"), None, 0, [], time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        decoder.train()
        perm = train_rows[torch.randperm(len(train_rows), generator=gen)]
        running = []
        for s in range(0, len(perm), cfg.batch_graphs):
            loss = _loss(model, decoder, bank, targets, perm[s:s + cfg.batch_graphs], cfg.aux_weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.grad_clip)
            opt.step()
            running.append(float(loss.detach()))
        model.eval()
        decoder.eval()
        with torch.no_grad():
            val = float(_loss(model, decoder, bank, targets, val_rows, cfg.aux_weight))
        history.append({"epoch": epoch, "train": sum(running) / len(running), "validation": val})
        if log is not None:
            log(history[-1])
        if val < best - 1e-4:
            best, best_epoch = val, epoch
            best_state = {k: copy.deepcopy(v) for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "validation": best, "epochs": len(history), "seconds": round(time.time() - t0),
            "target_columns": {t: len(c) for t, c in cols.items()}, "history": history}
