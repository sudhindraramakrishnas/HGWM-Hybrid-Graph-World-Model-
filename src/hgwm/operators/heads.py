"""MLP operator heads: z (from the encoder) + step features -> bounded outputs. [DOC §4.4]

The only operator family (Phase 5R): every head is differentiable, so the encoder is
trained through the operators by backprop.

  FractionHead   a share or ratio in [0, 1] (sigmoid): throughput, yield
  AllocationHead the granted share as a learned correction to the proportional rule
  LeadTimeHead   a probability for each delay class vs the supplier's quote (softmax over
                 DELAY_CLASSES) and the fill ratio in [0, 1] (sigmoid)

Lead time is a distribution because most orders arrive exactly on the quote: the point
estimate is the quote, and the useful signal is the risk of being late (Phase 5 finding).
Features are standardised with buffers set from training data (`set_normalization`).
Every head receives the full step-feature vector and reads only its `feature_set`'s columns
("full": all; "spec": action + exogenous only, Phase 6E test E).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

from hgwm.operators.features import (
    ALLOCATION_FEATURES,
    LEADTIME_FEATURES,
    PRODUCTION_FEATURES,
    YIELD_FEATURES,
    head_columns,
)

# Weeks of delay vs the quote, before any expedite. The ends are open: -1 means "-1 or
# earlier", +3 means "+3 or later" (train data: -1: 1%, 0: 77%, +1: 13%, +2: 5%, +3: 1%).
DELAY_CLASSES = (-1, 0, 1, 2, 3)
FRACTION_HEADS = ("allocation", "production", "yield_")


ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU}     # gelu: 6F world model (ReLU units died on h)


class _Head(nn.Module):
    def __init__(self, latent_dim: int, n_features: int, outputs: int, hidden: int, dropout: float,
                 columns: tuple[int, ...] | None = None, activation: str = "relu"):
        super().__init__()
        self.latent_dim = latent_dim
        self.columns = tuple(columns) if columns is not None else tuple(range(n_features))
        n = len(self.columns)
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("std", torch.ones(n))
        self.net = nn.Sequential(nn.Linear(latent_dim + n, hidden), ACTIVATIONS[activation](), nn.Dropout(dropout),
                                 nn.Linear(hidden, outputs))

    def set_normalization(self, features: np.ndarray) -> None:
        f = torch.as_tensor(np.asarray(features), dtype=self.mean.dtype)
        if f.shape[-1] != len(self.columns):
            f = f[..., list(self.columns)]
        self.mean.copy_(f.mean(0))
        self.std.copy_(f.std(0).clamp_min(1e-6))

    def raw(self, z: Tensor, features: Tensor) -> Tensor:
        x = (features[..., list(self.columns)].to(self.mean.dtype) - self.mean) / self.std
        return self.net(torch.cat([z.to(x.dtype), x], dim=-1))


class FractionHead(_Head):
    """A share or ratio in [0, 1]."""

    def __init__(self, latent_dim: int, n_features: int, hidden: int = 32, dropout: float = 0.1,
                 columns: tuple[int, ...] | None = None, activation: str = "relu"):
        super().__init__(latent_dim, n_features, 1, hidden, dropout, columns, activation)

    def forward(self, z: Tensor, features: Tensor) -> Tensor:
        return torch.sigmoid(self.raw(z, features)).squeeze(-1)


class AllocationHead(FractionHead):
    """Granted share as a learned, bounded correction to the proportional rule p.

        g = p + tanh(r) * (1 - p)   if r > 0     (grant more, never above 1)
        g = p + tanh(r) * p         otherwise    (grant less, never below 0)

    r = MLP(z, features) and its last layer starts at zero, so an untrained head IS the
    approved fallback exactly; training learns only the deviations (e.g. B's priority).
    """

    def __init__(self, latent_dim: int, n_features: int, hidden: int = 32, dropout: float = 0.1,
                 columns: tuple[int, ...] | None = None, activation: str = "relu"):
        super().__init__(latent_dim, n_features, hidden, dropout, columns, activation)
        self._prop = ALLOCATION_FEATURES.index("proportional_share")   # fixed rule: always read
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: Tensor, features: Tensor) -> Tensor:
        prop = features[..., self._prop].to(self.mean.dtype).clamp(0.0, 1.0)
        r = self.raw(z, features).squeeze(-1)
        return (prop + torch.tanh(r) * torch.where(r > 0, 1.0 - prop, prop)).clamp(0.0, 1.0)


class LeadTimeHead(_Head):
    """Delay-class logits (vs the quote) and the fill ratio in [0, 1]."""

    def __init__(self, latent_dim: int, n_features: int, hidden: int = 32, dropout: float = 0.1,
                 columns: tuple[int, ...] | None = None, activation: str = "relu"):
        super().__init__(latent_dim, n_features, len(DELAY_CLASSES) + 1, hidden, dropout, columns, activation)

    def logits(self, z: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        out = self.raw(z, features)
        return out[..., :-1], out[..., -1]

    def forward(self, z: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        """(probabilities [..., C] over DELAY_CLASSES, fill [...])."""
        delay_logits, fill_logit = self.logits(z, features)
        return torch.softmax(delay_logits, dim=-1), torch.sigmoid(fill_logit)


# --------------------------------------------------------------------------- delay distribution helpers

def delay_class(delay: Tensor | np.ndarray) -> Tensor:
    """Observed delay in weeks -> class index (open ends clipped)."""
    d = torch.as_tensor(np.asarray(delay), dtype=torch.float64).round()
    return (d.clamp(DELAY_CLASSES[0], DELAY_CLASSES[-1]) - DELAY_CLASSES[0]).long()


def _values(probs: Tensor) -> Tensor:
    return torch.tensor(DELAY_CLASSES, dtype=probs.dtype, device=probs.device)


def delay_mode(probs: Tensor) -> Tensor:
    """The most likely delay (weeks)."""
    return _values(probs)[probs.argmax(-1)]


def delay_expected(probs: Tensor) -> Tensor:
    """The mean delay (weeks); differentiable."""
    return (probs * _values(probs)).sum(-1)


def p_late(probs: Tensor) -> Tensor:
    """Probability of arriving after the quote."""
    return probs[..., DELAY_CLASSES.index(1):].sum(-1)


def sample_delay(probs: Tensor, generator: torch.Generator | None = None, u: Tensor | None = None) -> Tensor:
    """One Monte Carlo draw of the delay per row (Phase 6 rollouts). Inverse CDF on one uniform per
    row, so two models given the same generator seed draw with the same luck (E2 copies).
    `u`: the uniforms to use (linked delays, hgwm.operators.lateness)."""
    if u is None:
        u = torch.rand(probs.shape[:-1], generator=generator, dtype=probs.dtype, device=probs.device)
    cdf = probs.cumsum(-1) / probs.sum(-1, keepdim=True)
    idx = (cdf < u.unsqueeze(-1)).sum(-1).clamp(max=probs.shape[-1] - 1)
    return _values(probs)[idx]


class MLPOperators(nn.Module):
    """The four operators as MLP heads over the node encoding."""

    def __init__(self, latent_dim: int, hidden: int = 32, dropout: float = 0.1, feature_set: str = "full",
                 activation: str = "relu"):
        super().__init__()
        self.latent_dim = latent_dim
        self.feature_set = feature_set
        cols = {h: head_columns(feature_set, h) for h in ("allocation", "production", "yield", "lead_time")}
        a = activation
        self.allocation = AllocationHead(latent_dim, len(ALLOCATION_FEATURES), hidden, dropout, cols["allocation"], a)
        self.production = FractionHead(latent_dim, len(PRODUCTION_FEATURES), hidden, dropout, cols["production"], a)
        self.yield_ = FractionHead(latent_dim, len(YIELD_FEATURES), hidden, dropout, cols["yield"], a)
        self.lead_time = LeadTimeHead(latent_dim, len(LEADTIME_FEATURES), hidden, dropout, cols["lead_time"], a)

    def bind(self, head: str, z_rows: Tensor) -> Callable[[Tensor], Tensor]:
        """A features -> fraction function with the rows' encodings fixed (for apply.py)."""
        if head not in FRACTION_HEADS:
            raise ValueError(f"bind() takes one of {FRACTION_HEADS}; use bind_lead_time for lead time")
        module = getattr(self, head)
        return lambda features: module(z_rows, features)

    def bind_lead_time(self, z_rows: Tensor, point: Callable[[Tensor], Tensor] = delay_mode
                       ) -> tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
        """(delay_fn, fill_fn) for run_lead_time; `point` turns the distribution into weeks."""
        return (lambda f: point(self.lead_time(z_rows, f)[0]),
                lambda f: self.lead_time(z_rows, f)[1])
