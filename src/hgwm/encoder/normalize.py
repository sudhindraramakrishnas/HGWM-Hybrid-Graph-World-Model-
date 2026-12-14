"""Per-column feature scaling for the encoder, fitted on training weeks only.

Stock levels run from 0 to thousands, unit costs to 7,000, flags are 0/1. Each column
gets one of three treatments, chosen from the fit weeks:
  flag   only 0 / 1 values           -> unchanged
  logz   a quantity (|x| > threshold) -> sign(x) * log1p(|x|), then standardised
  z      anything else (fractions)    -> standardised
  hidden the generator's hidden dials (feature role HIDDEN) -> always 0, so the encoder
         never sees them (Phase 6E); scalers saved before 6E have no hidden columns
Constant columns keep std = 1 so they pass through centred (no division by zero).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch

from hgwm.data import feature_roles as fr
from hgwm.data.feature_roles import GLOBAL
from hgwm.data.splits import SplitConfig
from hgwm.encoder.config import ScalingConfig
from hgwm.graph.snapshots import GraphTensors

FLAG, ZSCORE, LOGZ, HIDDEN = "flag", "z", "logz", "hidden"
_MIN_STD = 1e-8


@dataclass(frozen=True)
class ColumnScale:
    kind: str
    mean: float
    std: float


@dataclass(frozen=True)
class FeatureScaler:
    columns: Mapping[str, tuple[str, ...]]          # node type (+ "global") -> column names
    scales: Mapping[str, tuple[ColumnScale, ...]]
    fit_weeks: tuple[int, int]

    def transform(self, node_type: str, x: np.ndarray) -> np.ndarray:
        """x [..., F] in raw units -> scaled float32 (same shape)."""
        x = np.asarray(x, dtype=np.float64)
        sc = self.scales[node_type]
        if x.shape[-1] != len(sc):
            raise ValueError(f"{node_type}: expected {len(sc)} columns, got {x.shape[-1]}")
        kind = np.array([s.kind for s in sc])
        mean = np.array([s.mean for s in sc])
        std = np.array([s.std for s in sc])
        out = np.where(kind == LOGZ, np.sign(x) * np.log1p(np.abs(x)), x)
        out = np.where(kind == FLAG, x, (out - mean) / std)
        out = np.where(kind == HIDDEN, 0.0, out)
        return out.astype(np.float32)

    def transform_torch(self, node_type: str, x: torch.Tensor) -> torch.Tensor:
        """`transform` for tensors (rollouts, Phase 6): same arithmetic, float32 out."""
        sc = self.scales[node_type]
        if x.shape[-1] != len(sc):
            raise ValueError(f"{node_type}: expected {len(sc)} columns, got {x.shape[-1]}")
        x = x.to(torch.float64)
        kind = [s.kind for s in sc]
        is_log = torch.tensor([k == LOGZ for k in kind])
        is_flag = torch.tensor([k == FLAG for k in kind])
        is_hidden = torch.tensor([k == HIDDEN for k in kind])
        mean = torch.tensor([s.mean for s in sc], dtype=torch.float64)
        std = torch.tensor([s.std for s in sc], dtype=torch.float64)
        out = torch.where(is_log, torch.sign(x) * torch.log1p(x.abs()), x)
        out = torch.where(is_flag, x, (out - mean) / std)
        out = torch.where(is_hidden, torch.zeros_like(out), out)
        return out.to(torch.float32)

    def column_transform(self, node_type: str, column: str, x: np.ndarray) -> np.ndarray:
        """Scale one column's values (e.g. a target) exactly as the inputs are scaled."""
        sc = self.scales[node_type][self.columns[node_type].index(column)]
        x = np.asarray(x, dtype=np.float64)
        if sc.kind == HIDDEN:
            return np.zeros_like(x, dtype=np.float32)
        if sc.kind == FLAG:
            return x.astype(np.float32)
        v = np.sign(x) * np.log1p(np.abs(x)) if sc.kind == LOGZ else x
        return ((v - sc.mean) / sc.std).astype(np.float32)

    def save(self, path: str | Path) -> None:
        payload = {"fit_weeks": list(self.fit_weeks),
                   "columns": {t: list(c) for t, c in self.columns.items()},
                   "scales": {t: [asdict(s) for s in sc] for t, sc in self.scales.items()}}
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "FeatureScaler":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return FeatureScaler(
            columns={t: tuple(c) for t, c in payload["columns"].items()},
            scales={t: tuple(ColumnScale(**s) for s in sc) for t, sc in payload["scales"].items()},
            fit_weeks=tuple(payload["fit_weeks"]),
        )


def state_weeks_for_split(cfg: SplitConfig, split: str = "train") -> tuple[int, int]:
    """Example k reads the state of week k-1, so a split's inputs come from these weeks."""
    first, last = cfg.splits[split]
    return first - 1, last - 1


def fit_scaler(tensors: GraphTensors, weeks: tuple[int, int], cfg: ScalingConfig = ScalingConfig(),
               extra: Iterable[GraphTensors] = ()) -> FeatureScaler:
    """Fit on weeks[0]..weeks[1] (inclusive) of `tensors` (and of any `extra` datasets)."""
    all_tensors = [tensors, *extra]
    columns = {t: tuple(n) for t, n in tensors.feature_names.items()}
    columns[GLOBAL] = tuple(tensors.global_feature_names)
    scales = {}
    for node_type, names in columns.items():
        values = np.concatenate([_fit_rows(t, node_type, weeks) for t in all_tensors], axis=0)
        scales[node_type] = tuple(ColumnScale(HIDDEN, 0.0, 1.0) if fr.role(node_type, c) == fr.HIDDEN
                                  else _fit_column(values[:, j], cfg) for j, c in enumerate(names))
    return FeatureScaler(columns=columns, scales=scales, fit_weeks=weeks)


def _fit_rows(tensors: GraphTensors, node_type: str, weeks: tuple[int, int]) -> np.ndarray:
    mask = (tensors.weeks >= weeks[0]) & (tensors.weeks <= weeks[1])
    if not mask.any():
        raise ValueError(f"no weeks in {weeks} to fit the scaler on")
    if node_type == GLOBAL:
        return tensors.global_x[mask].astype(np.float64)
    arr = tensors.x[node_type][mask]
    return arr.reshape(-1, arr.shape[-1]).astype(np.float64)


def _fit_column(v: np.ndarray, cfg: ScalingConfig) -> ColumnScale:
    if np.isin(v, (0.0, 1.0)).all():
        return ColumnScale(FLAG, 0.0, 1.0)
    kind = LOGZ if cfg.log_quantities and np.abs(v).max() > cfg.quantity_threshold else ZSCORE
    t = np.sign(v) * np.log1p(np.abs(v)) if kind == LOGZ else v
    std = float(t.std())
    return ColumnScale(kind, float(t.mean()), std if std > _MIN_STD else 1.0)
