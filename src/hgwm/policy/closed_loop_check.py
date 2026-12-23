"""E1 check: how far a rollout is from the truth, measured as in the white paper's section 13.2.

The error of one quantity at week h of the rollout is
    100 x sum |median path - truth| / sum |truth|     over start weeks and the items it applies to.
The same with the mean of the paths (`mean_error_pct`): the right summary for backlog, where most
paths have none and a few have a lot (the cost J averages over paths too). For backlog also
`shortage_score`: Brier score of P(backlog > 0) (share of paths) against whether there was one
(0 = perfect; `shortage_base` = always predicting the overall rate).
"""
from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

# quantity -> the items it is measured on (as scripts/backtest_rollout.py)
QUANTITIES = {"on_hand": "all", "started": "made", "receipts": "supplied", "in_transit": "supplied",
              "backlog": "finished"}
KEYS = ["dataset", "start", "h", "sku"]


def item_sets(net) -> dict[str, frozenset[str]]:
    """`supplied`: everything that arrives from a supplier or a parts line (not finished goods)."""
    def pick(ok) -> frozenset[str]:
        return frozenset(s for i, s in enumerate(net.skus) if ok(i))
    return {"all": pick(lambda i: True), "finished": pick(lambda i: bool(net.is_finished[i])),
            "made": pick(lambda i: bool(net.is_make[i])), "supplied": pick(lambda i: not bool(net.is_finished[i]))}


def path_summary(records: pd.DataFrame) -> pd.DataFrame:
    """Long table (h, sku, quantity, p10, p50, p90) over the paths of one run."""
    long = records.melt(["path", "h", "sku"], list(QUANTITIES), "quantity", "value")
    g = long.groupby(["h", "sku", "quantity"])["value"]
    q = g.quantile([0.1, 0.5, 0.9]).unstack().rename(columns={0.1: "p10", 0.5: "p50", 0.9: "p90"})
    return q.assign(mean=g.mean(), p_pos=g.apply(lambda v: float((v > 1e-9).mean()))).reset_index()


def compare(pred: pd.DataFrame, truth: pd.DataFrame, sets: dict[str, frozenset[str]]) -> pd.DataFrame:
    """Predictions joined to the truth (records of one path), on the items each quantity applies to."""
    t = truth.melt(["h", "sku"], list(QUANTITIES), "quantity", "truth")
    m = pred.merge(t, on=["h", "sku", "quantity"], how="left", validate="one_to_one")
    if m["truth"].isna().any():
        raise ValueError("the truth misses weeks or items of the prediction")
    keep = [sku in sets[QUANTITIES[q]] for sku, q in zip(m["sku"], m["quantity"])]
    return m[keep].reset_index(drop=True)


def error_table(rows: pd.DataFrame, horizons: Sequence[int]) -> pd.DataFrame:
    """One row per (run, model, quantity, h): error in % of the truth, bias in %, band coverage."""
    d = rows[rows["h"].isin(horizons)]
    d = d.assign(abs_err=(d["p50"] - d["truth"]).abs(), err=d["p50"] - d["truth"], size=d["truth"].abs(),
                 inside=(d["truth"] >= d["p10"] - 1e-9) & (d["truth"] <= d["p90"] + 1e-9))
    g = d.groupby(["run", "model", "quantity", "h"])
    size = g["size"].sum().clip(lower=1e-9)
    out = pd.DataFrame({"error_pct": 100 * g["abs_err"].sum() / size, "bias_pct": 100 * g["err"].sum() / size,
                        "coverage": g["inside"].mean(), "rows": g.size()})
    if "mean" in d.columns:
        d = d.assign(mean_abs=(d["mean"] - d["truth"]).abs(), mean_err=d["mean"] - d["truth"],
                     short=(d["truth"] > 1e-9).astype(float))
        g = d.groupby(["run", "model", "quantity", "h"])
        rate = g["short"].transform("mean")
        d = d.assign(sq=(d["p_pos"] - d["short"]) ** 2, sq_base=(rate - d["short"]) ** 2)
        g = d.groupby(["run", "model", "quantity", "h"])
        out = out.assign(mean_error_pct=100 * g["mean_abs"].sum() / size, mean_bias_pct=100 * g["mean_err"].sum() / size,
                         shortage_score=g["sq"].mean(), shortage_base=g["sq_base"].mean())
    return out.reset_index()
