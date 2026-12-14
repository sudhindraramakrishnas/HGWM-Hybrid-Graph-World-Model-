"""Phase 6F.8b: calibrated rollout bands - sample the operators' one-week residuals.

The operators predict a point value for allocation (granted share), throughput, yield and fill;
only the delay was sampled, so the P10-P90 bands of a rollout were far too narrow. Here each
operator keeps its one-week residuals (actual - predicted) from data the model did not train on
(the training seeds' validation weeks), binned by the predicted value: a prediction near 1 draws
from the small residuals seen near 1, a rationed one from the large ones. A rollout path then uses
clip(prediction + a drawn residual, 0, 1).

`persistent` (0..1) mixes in one draw per path and item that is held for the whole horizon:
value = prediction + sqrt(1 - p) * weekly draw + sqrt(p) * held draw, for errors that persist from
week to week (the variance stays that of one residual).

Open orders at the start: the planner-known start state expects every open purchase order on its
promise, in full. `OpenOrderPool` keeps, per supplier, what open orders actually did in the
validation weeks (weeks late vs the expected week, share delivered) and `sample_open_orders`
gives each path its own draw, so receipts of orders placed before the start are uncertain too.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from hgwm.transition.rollout_state import RolloutState
from hgwm.transition.state import WMState

OPERATORS = ("allocation", "production", "yield", "fill")
N_BINS = 10
MAX_PER_BIN = 4000
RESIDUALS_FILE = "residuals.json"


@dataclass(frozen=True)
class ResidualPool:
    edges: tuple[float, ...]                    # inner bin edges on the predicted value (ascending)
    residuals: tuple[tuple[float, ...], ...]    # per bin (len(edges) + 1 bins, none empty)

    @staticmethod
    def fit(pred: np.ndarray, actual: np.ndarray, n_bins: int = N_BINS, max_per_bin: int = MAX_PER_BIN,
            seed: int = 0) -> ResidualPool:
        pred, actual = np.asarray(pred, dtype=np.float64), np.asarray(actual, dtype=np.float64)
        ok = np.isfinite(pred) & np.isfinite(actual)
        pred, res = pred[ok], (actual - pred)[ok]
        if pred.size == 0:
            raise ValueError("no finite (prediction, actual) pairs to fit residuals on")
        edges = np.unique(np.quantile(pred, np.linspace(0, 1, n_bins + 1)[1:-1]))
        bins = np.searchsorted(edges, pred, side="right")
        rng = np.random.default_rng(seed)
        pools, keep = [], []
        for b in range(len(edges) + 1):
            r = res[bins == b]
            if r.size == 0:                    # ties can leave a bin empty: merge it into the next
                continue
            if r.size > max_per_bin:
                r = rng.choice(r, max_per_bin, replace=False)
            pools.append(tuple(float(x) for x in r))
            keep.append(b)
        kept_edges = tuple(float(edges[b - 1]) for b in keep[1:])
        return ResidualPool(kept_edges, tuple(pools))

    def _table(self) -> tuple[Tensor, Tensor, Tensor]:
        n = max(len(r) for r in self.residuals)
        table = torch.zeros(len(self.residuals), n, dtype=torch.float64)
        for i, r in enumerate(self.residuals):
            table[i, :len(r)] = torch.tensor(r, dtype=torch.float64)
        lengths = torch.tensor([len(r) for r in self.residuals], dtype=torch.float64)
        return torch.tensor(self.edges, dtype=torch.float64), table, lengths

    def draw(self, pred: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """One residual per element of `pred`, from the bin of its predicted value."""
        edges, table, lengths = self._table()
        p = pred.detach().to(torch.float64)
        b = torch.bucketize(p, edges, right=True)
        u = torch.rand(p.shape, generator=generator, dtype=torch.float64)
        idx = (u * lengths[b]).long().clamp(max=table.shape[1] - 1)
        return table[b, idx]

    def spread(self) -> list[float]:
        """Standard deviation of the residuals per bin (reports and tests)."""
        return [float(np.std(r)) for r in self.residuals]


@dataclass(frozen=True)
class OpenOrderPool:
    """Per supplier: (weeks late vs the planner's expected week, share delivered) of open orders."""
    outcomes: tuple[tuple[tuple[float, float], ...], ...]      # [n_sup][k] (delay, fill); may be empty

    @staticmethod
    def fit(supplier: np.ndarray, delay: np.ndarray, fill: np.ndarray, n_sup: int) -> OpenOrderPool:
        pairs = [tuple((float(d), float(f)) for d, f in zip(delay[supplier == s], fill[supplier == s]))
                 for s in range(n_sup)]
        everyone = tuple((float(d), float(f)) for d, f in zip(delay, fill))
        if not everyone:
            raise ValueError("no open orders to fit on")
        return OpenOrderPool(tuple(p if p else everyone for p in pairs))   # unseen supplier: pooled

    def _table(self) -> tuple[Tensor, Tensor]:
        n = max(len(o) for o in self.outcomes)
        table = torch.zeros(len(self.outcomes), n, 2, dtype=torch.float64)
        for i, o in enumerate(self.outcomes):
            table[i, :len(o)] = torch.tensor(o, dtype=torch.float64).reshape(-1, 2)
        return table, torch.tensor([len(o) for o in self.outcomes], dtype=torch.float64)


def sample_open_orders(state: RolloutState, pool: OpenOrderPool, supplier_of: Tensor,
                       generator: torch.Generator | None = None) -> RolloutState:
    """Each path's own arrival week and delivered quantity for the purchase orders open at the start.

    `supplier_of` [N] long: supplier index of each bought SKU (-1 elsewhere). Arrivals stay at or
    after the week after the start; the pipeline is rebuilt from the order book."""
    book, w = state.book, state.week
    table, lengths = pool._table()
    sup = supplier_of.clamp(min=0).view(*([1] * len(state.batch)), -1, 1).expand(book.qty.shape)
    mask = book.open_at(w) & (supplier_of >= 0).view(-1, 1)
    u = torch.rand(book.qty.shape, generator=generator, dtype=torch.float64)
    idx = (u * lengths[sup]).long().clamp(max=table.shape[1] - 1)
    draw = table[sup, idx]                                                    # [..., N, S, 2]
    arrival = torch.where(mask, (book.arrival + draw[..., 0]).clamp(min=w + 1), book.arrival)
    delivered = torch.where(mask, book.qty * draw[..., 1].clamp(0.0, 1.0), book.delivered)
    new = type(book)(book.base_week, book.qty, delivered, book.promised, arrival, book.exists)
    wm = WMState(state.wm.on_hand, new.physical(w, state.wm.horizon), state.wm.backlog)
    return type(state)(week=w, wm=wm, book=new, trailing=state.trailing, used=state.used,
                       yield_week=state.yield_week, observed=state.observed)


@dataclass(frozen=True)
class ResidualPools:
    pools: Mapping[str, ResidualPool]
    persistent: float = 0.0
    notes: dict = field(default_factory=dict)
    open_orders: OpenOrderPool | None = None

    def sample(self, op: str, pred: Tensor, generator: torch.Generator | None = None,
               held: Tensor | None = None) -> Tensor:
        """clip(pred + residual, 0, 1); `held` = this path's persistent draw for `op` (same shape)."""
        r = self.pools[op].draw(pred, generator)
        if self.persistent > 0 and held is not None:
            r = math.sqrt(1 - self.persistent) * r + math.sqrt(self.persistent) * held
        return (pred.to(torch.float64) + r).clamp(0.0, 1.0).to(pred.dtype)

    def save(self, path: str | Path) -> None:
        payload = {"persistent": self.persistent, "notes": self.notes,
                   "open_orders": [list(map(list, o)) for o in self.open_orders.outcomes] if self.open_orders else None,
                   "pools": {k: {"edges": list(p.edges), "residuals": [list(r) for r in p.residuals]}
                             for k, p in self.pools.items()}}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> ResidualPools:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        pools = {k: ResidualPool(tuple(v["edges"]), tuple(tuple(r) for r in v["residuals"]))
                 for k, v in raw["pools"].items()}
        unknown = set(pools) - set(OPERATORS)
        if unknown:
            raise ValueError(f"unknown operators in {path}: {sorted(unknown)}")
        oo = raw.get("open_orders")
        open_orders = OpenOrderPool(tuple(tuple((float(d), float(f)) for d, f in o) for o in oo)) if oo else None
        return ResidualPools(pools, float(raw.get("persistent", 0.0)), raw.get("notes", {}), open_orders)

    def with_persistent(self, p: float) -> ResidualPools:
        if not 0.0 <= p <= 1.0:
            raise ValueError("persistent share must be in [0, 1]")
        return ResidualPools(self.pools, p, self.notes, self.open_orders)
