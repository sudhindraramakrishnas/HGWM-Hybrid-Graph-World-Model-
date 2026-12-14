"""Phase 6F.7.5: how well the model's scenario effect matches the generator's.

Input: one row per (run, mode, variant, week h, quantity, SKU) with
  gen_effect   scenario - base, generator (ground truth; NaN for variant b)
  mean, p10, p50, p90   the model's paired effect over its paths (scenario path - base path)
  base_actual  the base run's actual value (scale of a cell)
  primary      the cell belongs to the scenario's directly affected items and quantity

direction  share of materially affected cells where the model's mean effect has the generator's sign
band       share of materially affected cells whose generator effect lies in the model's P10-P90
size       sum over weeks of |total effect over items|, model / generator (per scenario type, pooled runs)
slope      least-squares slope of model on generator effect (1 = right size and sign)
timing     share of runs whose week of peak |total effect| is within one week of the generator's
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_UNITS = 1.0          # a cell is materially affected when |generator effect| >= max(1 unit,
REL_SCALE = 0.05         #   5% of the base actual value)
RUN = ["dataset", "scenario", "start"]


def material(df: pd.DataFrame) -> pd.Series:
    return df["gen_effect"].abs() >= np.maximum(MIN_UNITS, REL_SCALE * df["base_actual"].abs())


def cell_scores(df: pd.DataFrame) -> dict:
    m = df[material(df)]
    if m.empty:
        return {"cells": 0, "direction": None, "band": None, "slope": None}
    sign_ok = np.sign(m["mean"].round(6)) == np.sign(m["gen_effect"])
    inside = (m["gen_effect"] >= m["p10"] - 1e-9) & (m["gen_effect"] <= m["p90"] + 1e-9)
    g, p = m["gen_effect"].to_numpy(), m["mean"].to_numpy()
    return {"cells": len(m), "direction": float(sign_ok.mean()), "band": float(inside.mean()),
            "slope": float((g * p).sum() / max((g * g).sum(), 1e-12))}


def weekly_totals(df: pd.DataFrame, col: str) -> pd.Series:
    """Total over items per run, quantity and week (quantities are never added together)."""
    return df.groupby(RUN + ["quantity", "h"])[col].sum()


def size_ratio(df: pd.DataFrame) -> float | None:
    gen = weekly_totals(df, "gen_effect").abs().sum()
    return float(weekly_totals(df, "mean").abs().sum() / gen) if gen > 0 else None


def timing(df: pd.DataFrame) -> dict:
    """Peak week of |total effect| per run: model vs generator."""
    g = weekly_totals(df, "gen_effect").abs().unstack("h")
    m = weekly_totals(df, "mean").abs().unstack("h")
    ok = g.max(axis=1) > 0
    if not ok.any():
        return {"runs": 0, "peak_within_1wk": None}
    gp, mp = g[ok].idxmax(axis=1), m[ok].idxmax(axis=1)
    return {"runs": int(ok.sum()), "peak_within_1wk": float(((gp - mp).abs() <= 1).mean()),
            "gen_peak_week_mean": float(gp.mean()), "model_peak_week_mean": float(mp.mean())}


def scenario_report(df: pd.DataFrame) -> dict:
    """Per scenario type and mode: run (a) scores (all cells, primary cells, per quantity) and the
    frozen-plan run (b) compared with (a)."""
    out = {}
    for (scen, mode), g in df.groupby(["scenario", "mode"]):
        a, b = g[g["variant"] == "a"], g[g["variant"] == "b"]
        pa, pb = a[a["primary"]], b[b["primary"]]
        rep = {"all": cell_scores(a), "primary": {**cell_scores(pa), "size": size_ratio(pa), **timing(pa)},
               "primary_per_quantity": {q: {**cell_scores(x), "size": size_ratio(x)} for q, x in pa.groupby("quantity")},
               "per_quantity": {q: {**cell_scores(x), "size": size_ratio(x)} for q, x in a.groupby("quantity")},
               "primary_total": {"generator": float(pa["gen_effect"].sum()), "model_a": float(pa["mean"].sum()),
                                 "model_b_frozen_plan": float(pb["mean"].sum())}}
        if "check" in a.columns and a["check"].any():
            ca = a[a["check"]]
            rep["check"] = {"size": size_ratio(ca), "generator": float(ca["gen_effect"].sum()),
                            "model_a": float(ca["mean"].sum())}
        out.setdefault(scen, {})[mode] = rep
    return out


def accepted(rep: dict, mode: str, min_direction: float = 0.8, size=(0.5, 2.0),
             extra: dict | None = None) -> dict:
    """6F.7 acceptance per scenario type: primary direction >= 80% and size ratio in 0.5-2x.
    `extra` per scenario: {"min_band": b, "check_size": (lo, hi)} (6F.7b)."""
    out = {}
    for scen, by_mode in rep.items():
        r = by_mode.get(mode, {})
        p = r.get("primary", {})
        d, s = p.get("direction"), p.get("size")
        ok = d is not None and s is not None and d >= min_direction and size[0] <= s <= size[1]
        more = (extra or {}).get(scen, {})
        if "min_band" in more:
            ok = ok and p.get("band") is not None and p["band"] >= more["min_band"]
        if "check_size" in more:
            c = r.get("check", {}).get("size")
            ok = ok and c is not None and more["check_size"][0] <= c <= more["check_size"][1]
        out[scen] = bool(ok)
    return out
