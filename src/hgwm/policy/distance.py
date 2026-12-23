"""E2: how far a policy's decisions are from past practice (the logged policy of the training data).

Each ordering decision (bought part, week) is described by hgwm.datagen.decisions:
cover, order_ratio, open_cover, expedite. Values are clipped to +-CLIP weeks and standardised with
the logged decisions' mean and spread. A decision's distance is its nearest-neighbour distance to
the logged decisions of the same part (training datasets only); a run's distance is the mean
over its decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

FEATURES = ("cover", "order_ratio", "open_cover", "expedite")
CLIP = 20.0


@dataclass(frozen=True)
class PracticeReference:
    mean: np.ndarray
    std: np.ndarray
    trees: dict[str, cKDTree]

    @staticmethod
    def fit(logged: pd.DataFrame) -> "PracticeReference":
        missing = [c for c in ("sku",) + FEATURES if c not in logged.columns]
        if missing:
            raise ValueError(f"logged decisions miss columns {missing}")
        x = _clip(logged)
        mean, std = x.mean(0), x.std(0)
        std = np.where(std > 1e-9, std, 1.0)
        z = (x - mean) / std
        skus = logged["sku"].to_numpy()
        trees = {s: cKDTree(z[skus == s]) for s in np.unique(skus)}
        return PracticeReference(mean, std, trees)

    def distance(self, decisions: pd.DataFrame) -> np.ndarray:
        """Nearest-neighbour distance of every decision row (NaN for a part with no logged decisions)."""
        z = (_clip(decisions) - self.mean) / self.std
        out = np.full(len(decisions), np.nan)
        skus = decisions["sku"].to_numpy()
        for s in np.unique(skus):
            tree = self.trees.get(s)
            if tree is None:
                continue
            rows = skus == s
            out[rows] = tree.query(z[rows])[0]
        return out


def _clip(df: pd.DataFrame) -> np.ndarray:
    return np.clip(df[list(FEATURES)].to_numpy(np.float64), -CLIP, CLIP)


def run_distances(records: pd.DataFrame, ref: PracticeReference,
                  keys=("dataset", "start", "condition", "policy")) -> pd.DataFrame:
    """Mean decision distance per run (bought parts only: rows with decision features)."""
    dec = records.dropna(subset=list(FEATURES))
    return (dec.assign(distance=ref.distance(dec)).groupby(list(keys))["distance"].mean()
            .rename("distance").reset_index())
