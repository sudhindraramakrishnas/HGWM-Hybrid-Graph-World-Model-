"""Temporal train / validation / test splits. [DOC §9.1, GUIDE Phase 2]

Examples are assigned by week, never shuffled. Two leakage rules follow from
the timing convention:

* a lead-time label is only known once the order is received, so inside a split
  ending at week E an order received after E is censored (`censor_after`);
* event windows from the answer key are attached per split for REPORTING only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SPLIT_ORDER = ("train", "validation", "test")


class SplitError(ValueError):
    """Invalid split configuration."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RollingOrigin(_Frozen):
    min_train_weeks: int = Field(ge=1)
    horizon_weeks: int = Field(ge=1)
    step_weeks: int = Field(ge=1)


class SplitConfig(_Frozen):
    splits: dict[str, tuple[int, int]]
    holdout_seeds: tuple[int, ...] = ()
    rolling_origin: RollingOrigin

    @model_validator(mode="after")
    def _ordered_and_disjoint(self) -> "SplitConfig":
        if tuple(self.splits) != SPLIT_ORDER:
            raise ValueError(f"splits must be exactly {SPLIT_ORDER} in that order")
        prev_end = None
        for name, (start, end) in self.splits.items():
            if start > end:
                raise ValueError(f"{name}: start {start} > end {end}")
            if prev_end is not None and start != prev_end + 1:
                raise ValueError(f"{name} must start the week after the previous split ends")
            prev_end = end
        return self

    def split_of(self, week: int) -> str | None:
        for name, (start, end) in self.splits.items():
            if start <= week <= end:
                return name
        return None

    def weeks(self, name: str) -> tuple[int, ...]:
        start, end = self.splits[name]
        return tuple(range(start, end + 1))


def load_split_config(path: str | Path) -> SplitConfig:
    path = Path(path)
    if not path.exists():
        raise SplitError(f"split config not found: {path}")
    try:
        return SplitConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as exc:
        raise SplitError(f"{path.name}: {exc}") from exc


def assign_splits(weeks, cfg: SplitConfig) -> pd.DataFrame:
    """week -> split name (weeks outside every split get None)."""
    return pd.DataFrame({"week": list(weeks), "split": [cfg.split_of(int(w)) for w in weeks]})


def rolling_origin_folds(cfg: SplitConfig) -> list[dict]:
    """Expanding-window folds inside train: fit 2..k, evaluate k+1..k+horizon."""
    start, end = cfg.splits["train"]
    ro = cfg.rolling_origin
    folds, origin = [], start + ro.min_train_weeks - 1
    while origin + ro.horizon_weeks <= end:
        folds.append({"fold": len(folds), "fit": [start, origin],
                      "evaluate": [origin + 1, origin + ro.horizon_weeks]})
        origin += ro.step_weeks
    return folds


def censor_after(lead_time_labels: pd.DataFrame, last_week: int) -> pd.DataFrame:
    """Lead-time labels as they were known at the end of `last_week`.

    Orders placed after `last_week` are dropped; orders received later are marked
    censored (their lead time is at least last_week - week_placed + 1).
    """
    lt = lead_time_labels[lead_time_labels["week_placed"] <= last_week].copy()
    late = lt["week_received"].isna() | (lt["week_received"] > last_week)
    lt["censored"] = late
    for col in ("week_received", "qty_received", "lead_time_wk", "delay_vs_quote_wk", "fill_ratio"):
        lt.loc[late, col] = float("nan")
    lt["min_lead_time_wk"] = (last_week - lt["week_placed"] + 1).where(late)
    return lt.reset_index(drop=True)


def event_windows(events: pd.DataFrame, cfg: SplitConfig) -> pd.DataFrame:
    """Answer-key events tagged with every split they overlap (reporting only)."""
    rows = []
    for e in events.itertuples(index=False):
        for name, (start, end) in cfg.splits.items():
            if e.week_start <= end and e.week_end >= start:
                rows.append({"split": name, "week_start": int(e.week_start), "week_end": int(e.week_end),
                             "type": e.type, "description": e.description})
    return pd.DataFrame(rows, columns=["split", "week_start", "week_end", "type", "description"])
