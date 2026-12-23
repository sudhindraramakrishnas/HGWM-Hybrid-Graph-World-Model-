"""Joint training of the encoder and the MLP operator heads by backprop (Phase 5R).

One step = a minibatch of state graphs (dataset, week k-1): encode them, take z for the
SKU nodes the operator rows refer to, run the heads on z + the step features, and sum
the operator losses. Teacher-forced and one-step (paper §5.3); multi-step rollout
training is Phase 7.

Losses are relative to a fixed baseline, so each is ~1 when the model is no better than
the baseline and the five operators get comparable weight:
  allocation / production / yield / fill   quantity-weighted absolute error of the ratio
      (= the error in real units; the median, which fits targets that pile up at 1)
  lead-time delay                           cross-entropy over DELAY_CLASSES
Baselines (train rows): the proportional rule, the mean throughput, the mean yield,
"delivers in full", and the class frequencies.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from hgwm.encoder.config import OperatorTrainConfig
from hgwm.encoder.dataset import GraphBank
from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    LEADTIME_FEATURES,
    PRODUCTION_FEATURES,
    YIELD_FEATURES,
)
from hgwm.operators.heads import DELAY_CLASSES, delay_class
from hgwm.operators.history import OperatorTables
from hgwm.operators.model import OperatorModel
from hgwm.transition.network import WMNetwork

LOSSES = ("allocation", "production", "yield", "delay", "fill")
EMPHASIS = {"rationed": 3.0, "late": 2.0}    # Phase 6F (D2): rationed allocation rows, late orders


TrainConfig = OperatorTrainConfig     # settings live in config/model.yaml (operators:)
DEFAULT_TRAIN = TrainConfig()


# --------------------------------------------------------------------------- data

@dataclass(frozen=True)
class RowSet:
    """One operator's rows: which graph and SKU node, step features, targets, weights."""
    graph_row: Tensor           # [R] long, row in the GraphBank
    sku_pos: Tensor             # [R] long, SKU position (WMNetwork / NS order)
    features: Tensor            # [R, F] float32
    target: Tensor              # [R] ratio target (fill for lead time)
    weight: Tensor              # [R] quantity: plan / allocated / started / ordered
    split: np.ndarray           # [R] "train" / "validation" / "test"
    frame: pd.DataFrame         # the source rows (for reporting)
    delay_class: Tensor | None = None   # lead time only
    emphasis: Tensor | None = None      # Phase 6F (D2): extra weight on hard rows (None = all 1)

    def w(self, idx: Tensor) -> Tensor:
        """Loss weight of rows `idx`: quantity x emphasis."""
        return self.weight[idx] * (self.emphasis[idx] if self.emphasis is not None else 1.0)

    def index(self, split: str) -> Tensor:
        return torch.from_numpy(np.flatnonzero(self.split == split))


_SPEC = {   # loss name -> (table attribute, features, target, weight)
    "allocation": ("allocation", ALLOCATION_FEATURES, "granted_share", "plan"),
    "production": ("production", PRODUCTION_FEATURES, "throughput", "allocated"),
    "yield": ("yield_", YIELD_FEATURES, "yield", "started"),
    "lead_time": ("lead_time", LEADTIME_FEATURES, "fill", "qty_ordered"),
}


@dataclass(frozen=True)
class TrainingData:
    bank: GraphBank
    rows: dict[str, RowSet]                 # allocation, production, yield, lead_time
    baseline: dict[str, float] = field(default_factory=dict)   # loss name -> train baseline loss

    @staticmethod
    def build(tables: OperatorTables, bank: GraphBank, net: WMNetwork, emphasis: bool = False) -> TrainingData:
        """`tables` = stack_tables(...) output with `dataset` and `split` columns. `emphasis` (6F, D2)
        weights rationed allocation rows x3 and late orders x2 in the losses and their baselines."""
        rows = {name: _rowset(getattr(tables, attr), feats, target, weight, bank, net, emphasis)
                for name, (attr, feats, target, weight) in _SPEC.items()}
        return TrainingData(bank, rows, _baselines(rows))

    def graphs(self, split: str) -> Tensor:
        """Graph rows that carry at least one row of `split`."""
        parts = [r.graph_row[r.index(split)] for r in self.rows.values()]
        return torch.unique(torch.cat(parts))


def _rowset(df: pd.DataFrame, feats, target: str, weight: str, bank: GraphBank, net: WMNetwork,
            emphasis: bool = False) -> RowSet:
    missing = [c for c in ("dataset", "split", "week", "sku", *feats, target, weight) if c not in df.columns]
    if missing:
        raise ValueError(f"operator table lacks {missing}")
    ds_index = {n: i for i, n in enumerate(bank.names)}
    unknown = set(df["dataset"]) - set(ds_index)
    if unknown:
        raise ValueError(f"datasets {sorted(unknown)} are not in the graph bank")
    graph_row = bank.rows(df["dataset"].map(ds_index).to_numpy(), df["week"].to_numpy() - 1)
    sku_pos = df["sku"].map({s: i for i, s in enumerate(net.skus)})
    if sku_pos.isna().any():
        raise ValueError("operator table has SKUs that are not in the network")
    return RowSet(
        graph_row=torch.from_numpy(np.asarray(graph_row)).long(),
        sku_pos=torch.from_numpy(sku_pos.to_numpy()).long(),
        features=torch.tensor(df[list(feats)].to_numpy(np.float64), dtype=torch.float32),
        target=torch.tensor(df[target].to_numpy(np.float64), dtype=torch.float32),
        weight=torch.tensor(df[weight].to_numpy(np.float64), dtype=torch.float32),
        split=df["split"].to_numpy(),
        frame=df.reset_index(drop=True),
        delay_class=delay_class(df["delay"].to_numpy()) if "delay" in df.columns else None,
        emphasis=_emphasis(df) if emphasis else None,
    )


def _emphasis(df: pd.DataFrame) -> Tensor:
    e = np.ones(len(df))
    if "granted_share" in df.columns and "proportional_share" in df.columns:
        e[((df["granted_share"] < 1) | (df["proportional_share"] < 1)).to_numpy()] = EMPHASIS["rationed"]
    if "delay" in df.columns:
        e[(df["delay"] > 0).to_numpy()] = EMPHASIS["late"]
    return torch.tensor(e, dtype=torch.float32)


def _wl1(pred: Tensor, target: Tensor, weight: Tensor) -> Tensor:
    return (weight * (pred - target).abs()).sum() / weight.sum().clamp_min(1e-9)


def _baselines(rows: dict[str, RowSet]) -> dict[str, float]:
    out = {}
    a = rows["allocation"]
    i = a.index("train")
    prop = a.features[i, ALLOCATION_FEATURES.index("proportional_share")]
    out["allocation"] = float(_wl1(prop, a.target[i], a.w(i)))
    for name in ("production", "yield"):
        r = rows[name]
        i = r.index("train")
        mean = (r.weight[i] * r.target[i]).sum() / r.weight[i].sum()
        out[name] = float(_wl1(mean.expand(len(i)), r.target[i], r.w(i)))
    lt = rows["lead_time"]
    i = lt.index("train")
    out["fill"] = float(_wl1(torch.ones(len(i)), lt.target[i], lt.w(i)))
    freq = torch.bincount(lt.delay_class[i], minlength=len(DELAY_CLASSES)).float() + 0.5
    prior = (freq / freq.sum()).log()
    out["delay"] = float(_delay_loss(prior.expand(len(i), -1), lt, i))
    return {k: max(v, 1e-6) for k, v in out.items()}


# --------------------------------------------------------------------------- forward + loss

def set_head_normalization(model: OperatorModel, data: TrainingData) -> None:
    """Standardise each head's step features with train-row statistics."""
    for head, name in (("allocation", "allocation"), ("production", "production"), ("yield_", "yield"),
                       ("lead_time", "lead_time")):
        r = data.rows[name]
        getattr(model.heads, head).set_normalization(r.features[r.index("train")].numpy())


def _select(r: RowSet, slot: Tensor, idx: Tensor) -> Tensor:
    """Rows of `idx` whose graph is in the current batch."""
    return idx[slot[r.graph_row[idx]] >= 0]


def forward_rows(model: OperatorModel, data: TrainingData, graph_rows: Tensor,
                 row_index: dict[str, Tensor]) -> dict[str, tuple]:
    """Head outputs for the given rows (all of whose graphs must be in `graph_rows`)."""
    z = model.encode(data.bank, graph_rows)
    slot = torch.full((data.bank.n_graphs,), -1, dtype=torch.long)
    slot[graph_rows] = torch.arange(len(graph_rows))
    out = {}
    for name, idx in row_index.items():
        r = data.rows[name]
        z_rows = z[slot[r.graph_row[idx]], r.sku_pos[idx]]
        head = model.heads.yield_ if name == "yield" else getattr(model.heads, name)
        if name == "lead_time":
            delay_logits, fill_logit = head.logits(z_rows, r.features[idx])
            out[name] = (delay_logits, torch.sigmoid(fill_logit))
        else:
            out[name] = (head(z_rows, r.features[idx]),)
    return out


def losses(data: TrainingData, outputs: dict[str, tuple], row_index: dict[str, Tensor]) -> dict[str, Tensor]:
    """Baseline-relative losses (1.0 = as good as the baseline)."""
    out = {}
    for name in ("allocation", "production", "yield"):
        r, idx = data.rows[name], row_index[name]
        if len(idx):
            out[name] = _wl1(outputs[name][0], r.target[idx], r.w(idx)) / data.baseline[name]
    r, idx = data.rows["lead_time"], row_index["lead_time"]
    if len(idx):
        delay_logits, fill = outputs["lead_time"]
        out["delay"] = _delay_loss(delay_logits, r, idx) / data.baseline["delay"]
        out["fill"] = _wl1(fill, r.target[idx], r.w(idx)) / data.baseline["fill"]
    return out


def _delay_loss(logits: Tensor, r: RowSet, idx: Tensor) -> Tensor:
    """Cross-entropy (log-probabilities accepted), weighted by emphasis when set."""
    ce = nn.functional.cross_entropy(logits, r.delay_class[idx], reduction="none")
    if r.emphasis is None:
        return ce.mean()
    e = r.emphasis[idx]
    return (ce * e).sum() / e.sum()


def _batch_rows(data: TrainingData, graph_rows: Tensor, split_index: dict[str, Tensor]) -> dict[str, Tensor]:
    slot = torch.full((data.bank.n_graphs,), -1, dtype=torch.long)
    slot[graph_rows] = torch.arange(len(graph_rows))
    return {name: _select(data.rows[name], slot, idx) for name, idx in split_index.items()}


@torch.no_grad()
def evaluate(model: OperatorModel, data: TrainingData, split: str, chunk: int = 1024) -> dict[str, float]:
    """Baseline-relative loss per operator on a whole split (row-weighted over chunks)."""
    model.eval()
    split_index = {name: r.index(split) for name, r in data.rows.items()}
    graphs = data.graphs(split)
    outlook = _has_outlook(model, data)
    totals: dict[str, list[float]] = {k: [0.0, 0.0] for k in (*LOSSES, "outlook")}
    for start in range(0, len(graphs), chunk):
        g = graphs[start:start + chunk]
        idx = _batch_rows(data, g, split_index)
        for name, value in losses(data, forward_rows(model, data, g, idx), idx).items():
            n = len(idx["lead_time" if name in ("delay", "fill") else name])
            totals[name][0] += float(value) * n
            totals[name][1] += n
        if outlook:
            totals["outlook"][0] += float(model.outlook_loss(data.bank)) * len(g)
            totals["outlook"][1] += len(g)
    out = {k: (s / n if n else float("nan")) for k, (s, n) in totals.items()}
    if not outlook:
        out.pop("outlook")
    out["total"] = float(np.nansum([out[k] for k in LOSSES]))
    if outlook:
        out["total"] += model.cfg.outlook_weight * out["outlook"]
    return out


def _param_groups(model, cfg: TrainConfig) -> list[dict]:
    """One group, or (6F.4b fine-tuning) the encoder at lr x encoder_lr_scale (0 = frozen)."""
    scale = getattr(cfg, "encoder_lr_scale", 1.0)
    if scale == 1.0 or not hasattr(model, "memory"):
        return [{"params": list(model.parameters())}]
    from hgwm.encoder.pretrain import encoder_parameters
    enc = list(encoder_parameters(model))
    ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in ids]
    if scale == 0:
        for p in enc:
            p.requires_grad_(False)
        return [{"params": rest}]
    return [{"params": rest}, {"params": enc, "lr": cfg.lr * scale}]


def _has_outlook(model, data: TrainingData) -> bool:
    return getattr(model, "outlook", None) is not None and getattr(data.bank, "outlook", None) is not None


@torch.no_grad()
def predict(model: OperatorModel, data: TrainingData, split: str) -> dict[str, dict[str, np.ndarray]]:
    """Per-row predictions for a split: fractions, or (delay probabilities, fill) for lead time."""
    model.eval()
    split_index = {name: r.index(split) for name, r in data.rows.items()}
    out = forward_rows(model, data, data.graphs(split), split_index)
    res = {name: {"rows": split_index[name].numpy(), "pred": out[name][0].numpy()}
           for name in ("allocation", "production", "yield")}
    delay_logits, fill = out["lead_time"]
    res["lead_time"] = {"rows": split_index["lead_time"].numpy(),
                        "probs": torch.softmax(delay_logits, -1).numpy(), "fill": fill.numpy()}
    return res


# --------------------------------------------------------------------------- training loop

@dataclass
class TrainResult:
    model: OperatorModel
    best_epoch: int
    history: list[dict]
    seconds: float


def train_operator_model(model: OperatorModel, data: TrainingData, cfg: TrainConfig = DEFAULT_TRAIN,
                         seed: int = 0, log=None, track_train: bool = False) -> TrainResult:
    """Adam(W) on the summed losses; stop early on the validation total; restore the best weights.
    `track_train`: also score the train split each epoch, as validation is (learning curves only;
    no effect on the weights)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    set_head_normalization(model, data)
    opt = torch.optim.AdamW(_param_groups(model, cfg), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_index = {name: r.index("train") for name, r in data.rows.items()}
    train_graphs = data.graphs("train")
    best, best_state, best_epoch, history, t0 = float("inf"), None, 0, [], time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = train_graphs[torch.randperm(len(train_graphs), generator=gen)]
        running = []
        for start in range(0, len(perm), cfg.batch_graphs):
            g = perm[start:start + cfg.batch_graphs]
            idx = _batch_rows(data, g, train_index)
            parts = losses(data, forward_rows(model, data, g, idx), idx)
            if not parts:
                continue
            if getattr(model, "aux_weight", 0) and data.bank.aux is not None:     # 6F (D1): encoder's own loss
                parts["aux"] = model.aux_weight * model.aux_loss(data.bank)
            if _has_outlook(model, data):                                          # 6G: outlook heads
                parts["outlook"] = model.cfg.outlook_weight * model.outlook_loss(data.bank)
            loss = torch.stack(list(parts.values())).sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            running.append(float(loss))
        val = evaluate(model, data, "validation")
        history.append({"epoch": epoch, "train_total": float(np.mean(running)), **{f"val_{k}": v for k, v in val.items()}})
        if track_train:
            history[-1].update({f"train_{k}": v for k, v in evaluate(model, data, "train").items()})
        if log is not None:
            log(history[-1])
        if val["total"] < best - 1e-4:
            best, best_epoch, best_state = val["total"], epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= cfg.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model.eval(), best_epoch, history, time.time() - t0)
