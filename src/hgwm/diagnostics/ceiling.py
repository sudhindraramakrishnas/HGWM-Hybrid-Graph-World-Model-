"""Best possible operator predictions on synthetic data (Phase 6E, test B).

The generator is re-run with its diagnostics trace, which records the hidden values behind
every outcome: each supplier response's miss probability, availability, drift and freight
state, and each line-week's capacity, plans, stock, priorities and allocation. From these,
the best prediction any model could make for each operator row is computed exactly:

  delay        the true probabilities of the delay classes (no model can beat their log loss
               or Brier score on average)
  fill         the median share delivered (the best point forecast under absolute error)
  allocation   the generator's own rationing with the true priorities (zero error), and the
               median allocation when the weekly priority draw is unknown (what a planner
               who knew the rule, stock and S&OP boosts, but not that draw, could reach)
  production   the median units started given the allocation (efficiency noise unknown)
  yield        the median good units given the units started (yield noise unknown)

The ceiling is the error of these best predictions against what happened: the part of the
error no model can remove. Output tables are keyed like the operator tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hgwm.datagen.calibration import Calibration
from hgwm.datagen.config import GeneratorConfig, SupplierBehaviour
from hgwm.datagen.generate import generate_seed
from hgwm.datagen.make import _fit_capacity, ration_materials
from hgwm.datagen.state import build_network
from hgwm.operators.heads import DELAY_CLASSES

PRIORITY_DRAWS = 200


@dataclass(frozen=True)
class CeilingTables:
    lead_time: pd.DataFrame      # po_id, p_class_<d> ..., fill_best
    allocation: pd.DataFrame     # week, sku, alloc_true_rule, alloc_known_median
    production: pd.DataFrame     # week, sku, started_best
    yield_: pd.DataFrame         # week, sku, good_best


def trace_seed(cfg: GeneratorConfig, calib: Calibration, seed: int) -> tuple[list[dict], list[dict]]:
    """(purchase-order records, line-week records) of one seed."""
    pos, lines = [], []

    def record(kind: str, rec: dict) -> None:
        (pos if kind == "po" else lines).append(rec)
    generate_seed(cfg, calib, seed, trace=record)
    return pos, lines


# --------------------------------------------------------------------------- lead time

def delay_distribution(p_miss: float, drift: int, freight_active: bool, quote: int,
                       beh: SupplierBehaviour) -> np.ndarray:
    """Exact probabilities of the delay classes (DELAY_CLASSES, ends open) for one order,
    mirroring datagen.supply._supplier_response."""
    kinds = _normalised(beh.miss_kind)
    late = _normalised(beh.late_weeks)
    outcomes = [(1.0 - p_miss, 0, False)]
    for kind, pk in kinds.items():
        if kind in ("late", "both"):
            outcomes += [(p_miss * pk * pl, int(weeks), True) for weeks, pl in late.items()]
        else:
            outcomes.append((p_miss * pk, 0, True))
    outcomes = [(p, d + drift, miss) for p, d, miss in outcomes]
    if freight_active:
        fp = beh.freight_delay_prob
        outcomes = [o for p, d, m in outcomes for o in ((p * fp, d + 1, m), (p * (1 - fp), d, m))]
    final = []
    for p, d, miss in outcomes:
        if not miss and d == 0 and quote >= 2:
            final += [(p * beh.early_prob, -1), (p * (1 - beh.early_prob), 0)]
        else:
            final.append((p, d))
    probs = np.zeros(len(DELAY_CLASSES))
    for p, d in final:
        probs[int(np.clip(d, DELAY_CLASSES[0], DELAY_CLASSES[-1])) - DELAY_CLASSES[0]] += p
    return probs


def fill_median(qty: int, p_miss: float, availability: float, beh: SupplierBehaviour) -> float:
    """Median of received / ordered: full availability-limited quantity unless short-shipped
    (short shipments are always below it, so the median is the point mass when it holds ≥ 50%)."""
    base = qty if availability >= 1 else int(qty * availability)
    kinds = _normalised(beh.miss_kind)
    p_short = p_miss * (kinds.get("short", 0.0) + kinds.get("both", 0.0))
    if p_short < 0.5:
        return base / qty
    lo, hi = beh.short_fraction
    return int(base * (lo + (hi - lo) * (0.5 / p_short))) / qty


def lead_time_ceiling(pos: list[dict], beh: SupplierBehaviour) -> pd.DataFrame:
    rows = []
    for r in pos:
        probs = delay_distribution(r["p_miss"], r["drift"], r["freight_active"], r["quote"], beh)
        rows.append({"po_id": r["po_id"], **{f"p_class_{d}": float(p) for d, p in zip(DELAY_CLASSES, probs)},
                     "fill_best": fill_median(r["qty"], r["p_miss"], r["availability"], beh)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- production chain

def production_ceiling(lines: list[dict], cfg: GeneratorConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median units started (efficiency noise unknown) and median good units (yield noise unknown).
    Both outcomes are monotone in their noise, so the median follows from the noise median."""
    eff = cfg.operations.efficiency
    noise_median = float(np.clip(eff.mean, eff.floor, 1.0))
    prod, yld = [], []
    for r in lines:
        alloc, cap = r["alloc"], r["cap"]
        util = sum(alloc.values()) / cap if cap > 0 else 0.0
        congestion = eff.congestion_loss * max(0.0, util - eff.congestion_start) / (1 - eff.congestion_start)
        rate = float(np.clip(noise_median - congestion, eff.floor, 1.0))
        for p, n in alloc.items():
            prod.append({"week": r["week"], "sku": p, "started_best": min(n, int(round(n * rate)))})
            m = cfg.operations.yield_[p][0]
            yld.append({"week": r["week"], "sku": p, "good_best": int(round(r["started"][p] * min(1.0, m)))})
    return pd.DataFrame(prod), pd.DataFrame(yld)


def allocation_ceiling(lines: list[dict], cfg: GeneratorConfig, seed: int,
                       draws: int = PRIORITY_DRAWS) -> pd.DataFrame:
    """The generator's rationing with the true priorities, and the median over unknown weekly
    priority draws (S&OP boosts known)."""
    children = build_network(cfg).children
    spec = cfg.operations.allocation
    rng = np.random.default_rng(seed)
    rows = []
    for r in lines:
        runnable, _ = _fit_capacity(r["plan"], r["cap"])
        true_alloc, _ = ration_materials(runnable, r["on_hand"], children, r["priority"])
        known = _known_priority_median(runnable, r, children, spec, rng, draws)
        for p in r["plan"]:
            rows.append({"week": r["week"], "sku": p, "alloc_true_rule": true_alloc[p],
                         "alloc_known_median": known[p], "alloc_recorded": r["alloc"][p]})
    return pd.DataFrame(rows)


def _known_priority_median(runnable, rec, children, spec, rng, draws) -> dict[str, float]:
    if not _scarce(runnable, rec["on_hand"], children):
        return {p: float(q) for p, q in runnable.items()}
    samples = []
    for _ in range(draws):
        prio = {p: spec.priority_mean.get(p, 1.0) * rec["boost"][p] * float(rng.lognormal(0, spec.priority_log_sd))
                for p in runnable}
        samples.append(ration_materials(runnable, rec["on_hand"], children, prio)[0])
    return {p: float(np.median([s[p] for s in samples])) for p in runnable}


def _scarce(plan, on_hand, children) -> bool:
    need: dict[str, int] = {}
    for p, q in plan.items():
        for c, per in children.get(p, ()):
            need[c] = need.get(c, 0) + q * per
    return any(n > int(on_hand.get(c, 0)) for c, n in need.items())


def ceiling_tables(cfg: GeneratorConfig, calib: Calibration, seed: int) -> CeilingTables:
    pos, lines = trace_seed(cfg, calib, seed)
    prod, yld = production_ceiling(lines, cfg)
    return CeilingTables(lead_time_ceiling(pos, cfg.operations.supplier),
                         allocation_ceiling(lines, cfg, seed), prod, yld)


def _normalised(probs) -> dict:
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}
