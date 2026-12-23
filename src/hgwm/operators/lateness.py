"""Lateness the operator heads leave out (backlog diagnosis, 21 Dec).

  LotLateness      the chance that an in-house lot finishes a week after its planned week, from how
                   loaded its line is: `busy` (started / available capacity at or above a threshold)
                   this week, and `memory`, an exponentially weighted average of `busy` in past weeks.
  SupplierPatches  delays of one supplier move together: each delay's random number is
                       u = Phi(sqrt(rho) z + sqrt(1 - rho) e),   z(t+1) = phi z(t) + noise,
                   z shared by all the supplier's orders of a week. A delay keeps the odds of the delay
                   head on average; only the clustering is added. At the start z is drawn given the
                   deliveries seen so far (importance resampling), never later ones.
  late_shift       moves the head's log-odds of being late by a constant (0 = as trained).

All are fitted on the training datasets' history (scripts/fit_lateness.py) and saved in lateness.json.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

DTYPE = torch.float64
LATENESS_FILE = "lateness.json"
PARTICLES, HISTORY_WEEKS = 400, 26
_EPS = 1e-9


@dataclass(frozen=True)
class LotLateness:
    threshold: float
    decay: float
    coef: tuple[tuple[float, float, float], ...]      # per copy: intercept, busy, memory
    extra_weeks: int = 1

    def busy(self, load: Tensor) -> Tensor:
        return (load >= self.threshold).to(DTYPE)

    def advance(self, memory: Tensor, busy: Tensor) -> Tensor:
        """Memory after a week with `busy`."""
        return self.decay * memory + (1 - self.decay) * busy

    def probability(self, busy: Tensor, memory: Tensor, copy: int) -> Tensor:
        a, b, c = self.coef[copy % len(self.coef)]
        return torch.sigmoid(a + b * busy + c * memory)


@dataclass(frozen=True)
class SupplierPatches:
    rho: float
    phi: float

    def __post_init__(self):
        if not (0 <= self.rho < 1 and 0 <= self.phi < 1):
            raise ValueError("rho and phi must be in [0, 1)")

    def advance(self, z: Tensor, generator: torch.Generator | None) -> Tensor:
        eps = torch.randn(z.shape, generator=generator, dtype=DTYPE)
        return self.phi * z + math.sqrt(1 - self.phi ** 2) * eps

    def uniform(self, z: Tensor, generator: torch.Generator | None, low: Tensor | None = None) -> Tensor:
        """A draw of u given z, restricted to u > low (`low` = 0 where nothing is known)."""
        v = torch.rand(z.shape, generator=generator, dtype=DTYPE)
        if low is not None:
            floor = self.below(low, z)
            v = floor + (1 - floor) * v
        x = math.sqrt(self.rho) * z + math.sqrt(1 - self.rho) * torch.special.ndtri(v.clamp(_EPS, 1 - _EPS))
        u = torch.special.ndtr(x)
        return u if low is None else torch.maximum(u, low)

    def below(self, u: Tensor, z: Tensor) -> Tensor:
        """P(draw <= u | z)."""
        x = torch.special.ndtri(u.clamp(0.0, 1.0))
        return torch.special.ndtr((x - math.sqrt(self.rho) * z) / math.sqrt(1 - self.rho))


@dataclass(frozen=True)
class Lateness:
    lots: LotLateness | None = None
    patches: SupplierPatches | None = None
    late_shift: float = 0.0
    notes: dict | None = None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Lateness":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        lots, patches = raw.get("lots"), raw.get("patches")
        return Lateness(LotLateness(**{**lots, "coef": tuple(map(tuple, lots["coef"]))}) if lots else None,
                        SupplierPatches(**patches) if patches else None, float(raw.get("late_shift", 0.0)),
                        raw.get("notes"))


def shift_late(probs: Tensor, shift: float, first_late: int) -> Tensor:
    """Move the log-odds of the classes from `first_late` on by `shift` (kept proportions within)."""
    if shift == 0.0:
        return probs
    late = probs[..., first_late:].sum(-1, keepdim=True).clamp(_EPS, 1 - _EPS)
    new = torch.sigmoid(torch.logit(late) + shift)
    return torch.cat([probs[..., :first_late] * (1 - new) / (1 - late), probs[..., first_late:] * new / late], dim=-1)


# --------------------------------------------------------------------------- the start of a rollout

@dataclass(frozen=True)
class SeenOrders:
    """Purchase orders placed by the start week, with what was known at its close."""
    supplier: np.ndarray        # [K] supplier index
    age: np.ndarray             # [K] weeks before the start week it was placed (0 = start week)
    low: np.ndarray             # [K] u is above this ...
    high: np.ndarray            # [K] ... and at most this, given the model's odds


def start_factors(patches: SupplierPatches, seen: SeenOrders, n_sup: int, paths: int,
                  generator: torch.Generator | None) -> Tensor:
    """[paths, n_sup, HISTORY_WEEKS] z by age (index 0 = start week), drawn given the seen orders."""
    m = PARTICLES
    z = torch.empty(n_sup, m, HISTORY_WEEKS, dtype=DTYPE)
    z[..., -1] = torch.randn(n_sup, m, generator=generator, dtype=DTYPE)
    for a in range(HISTORY_WEEKS - 2, -1, -1):
        z[..., a] = patches.advance(z[..., a + 1], generator)
    logw = torch.zeros(n_sup, m, dtype=DTYPE)
    for s, a, lo, hi in zip(seen.supplier, seen.age, seen.low, seen.high):
        if a >= HISTORY_WEEKS:
            continue
        zz = z[int(s), :, int(a)]
        p = patches.below(torch.tensor(float(hi), dtype=DTYPE), zz) - patches.below(torch.tensor(float(lo), dtype=DTYPE), zz)
        logw[int(s)] += torch.log(p.clamp_min(1e-12))
    w = torch.softmax(logw, dim=-1)
    pick = torch.multinomial(w, paths, replacement=True, generator=generator)                  # [n_sup, paths]
    return torch.stack([z[s, pick[s]] for s in range(n_sup)], dim=1)
