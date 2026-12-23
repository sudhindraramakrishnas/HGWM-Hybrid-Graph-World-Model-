"""Tables of the backlog diagnosis (scripts/backlog_diagnosis.py): HGWM's averages against the
generator's averages under new luck.

    python scripts/backlog_diagnosis_report.py artifacts/backlog_diagnosis
Writes chain.csv, spread.csv, swaps.csv, fixes.csv, reactions.csv (those whose runs exist).
Intervals: 95%, bootstrap over the start weeks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

START = ["dataset", "start"]
N_BOOT = 2000


def load(root: Path, stage: str) -> pd.DataFrame | None:
    files = sorted(root.glob(f"{stage}_*/paths.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def finished_items(root: Path) -> frozenset[str]:
    import yaml
    net = yaml.safe_load((root.parents[1] / "config" / "data_gen_large.yaml").read_text(encoding="utf-8"))
    return frozenset(net["demand"]["base_weekly"])


def bias(model: pd.Series, ref: pd.Series) -> tuple[float, float, float]:
    """100 x (sum model / sum reference - 1), bootstrap over starts (both indexed by start)."""
    m, r = model.align(ref, join="inner")
    assert len(m) == len(model) == len(ref)
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), N_BOOT)
    boot = 100 * ((w @ m.to_numpy()) / (w @ r.to_numpy()) - 1)
    return 100 * (m.sum() / r.sum() - 1), *np.nanpercentile(boot, [2.5, 97.5])


def chain_rows(d: pd.DataFrame, finished: frozenset[str]) -> pd.DataFrame:
    """The steps of the supply chain as columns (pumps: finished items; parts: the rest)."""
    fg = d["sku"].isin(finished)
    d = d.assign(pumps_started=d["started"].where(fg, 0.0), parts_started=d["started"].where(~fg, 0.0),
                 parts_received=d["receipts"].where(~fg, 0.0), parts_stock=d["on_hand"].where(~fg, 0.0),
                 parts_out=((d["on_hand"] < 1) & ~fg).astype(float), pump_stock=d["on_hand"].where(fg, 0.0))
    d = d.assign(pumps_available=d["pump_stock"] + d["shipped"].where(fg, 0.0))
    return d


CHAIN = ["ordered", "parts_received", "parts_started", "parts_stock", "parts_out", "pumps_started",
         "pumps_available", "shipped", "shortfall", "cancelled", "backlog"]


def compare(d: pd.DataFrame, ref: pd.DataFrame, cols, weeks) -> list[dict]:
    rows = []
    for label, (lo, hi) in weeks.items():
        m = d[d["h"].between(lo, hi)].groupby(START)[cols].sum() / d.groupby(START)["path"].nunique().iloc[0]
        r = ref[ref["h"].between(lo, hi)].groupby(START)[cols].sum() / ref.groupby(START)["path"].nunique().iloc[0]
        for c in cols:
            b, a, z = bias(m[c], r[c])
            rows.append({"weeks": label, "step": c, "bias_pct": b, "low": a, "high": z})
    return rows


WEEKS = {"1-4": (1, 4), "5-8": (5, 8), "9-13": (9, 13), "1-13": (1, 13)}


def chain(base: pd.DataFrame, finished) -> pd.DataFrame:
    d, out = chain_rows(base, finished), []
    for split in ("all", "validation", "training"):
        x = d if split == "all" else d[d["split"] == split]
        for mode in x["mode"].unique():
            ref = x[(x["mode"] == mode) & (x["side"] == "generator") & (x["variant"] == "base")]
            for v in x.loc[(x["mode"] == mode) & (x["side"] == "hgwm"), "variant"].unique():
                m = x[(x["mode"] == mode) & (x["side"] == "hgwm") & (x["variant"] == v)]
                out += [{"split": split, "mode": mode, "variant": v, **r} for r in compare(m, ref, CHAIN, WEEKS)]
    return pd.DataFrame(out)


def spread(base: pd.DataFrame, finished) -> pd.DataFrame:
    """Path-to-path spread per start, week and item (averaged), and how often items run out together."""
    d = chain_rows(base, finished)
    d = d[d["variant"] == "base"]
    rows = []
    for (mode, side), x in d.groupby(["mode", "side"]):
        fg = x[x["sku"].isin(finished)]
        parts = x[~x["sku"].isin(finished)]
        for label, (lo, hi) in WEEKS.items():
            f, p = fg[fg["h"].between(lo, hi)], parts[parts["h"].between(lo, hi)]
            key = [*START, "h", "sku"]
            tot = f.groupby([*START, "h", "path"])["pumps_available"].sum().groupby([*START, "h"]).std().mean()
            sd = f.groupby(key)["pumps_available"].std()
            indep = np.sqrt((sd ** 2).groupby([*START, "h"]).sum()).mean()
            n_out = p.groupby([*START, "h", "path"])["parts_out"].sum()
            short = f.groupby([*START, "h", "path"])["shortfall"].sum()
            n_short = (f["shortfall"] > 0.5).groupby([f[c] for c in [*START, "h", "path"]]).sum()
            rows.append({"mode": mode, "side": side, "weeks": label,
                         "sd_pumps_available_per_pump": sd.mean(), "sd_total_pumps": tot, "sd_total_if_independent": indep,
                         "sd_part_stock": p.groupby(key)["on_hand"].std().mean(),
                         "parts_out_per_week": n_out.mean(), "share_weeks_3plus_parts_out": (n_out >= 3).mean(),
                         "share_pump_weeks_short": (f["shortfall"] > 0.5).mean(),
                         "units_per_short_pump_week": f.loc[f["shortfall"] > 0.5, "shortfall"].mean(),
                         "share_weeks_any_pump_short": (n_short > 0).mean(), "shortfall_p99_week": short.quantile(0.99)})
    return pd.DataFrame(rows)


def swaps(base: pd.DataFrame, sw: pd.DataFrame, finished) -> pd.DataFrame:
    cols = ["pumps_available", "parts_out", "shortfall", "cancelled", "backlog"]
    b, s, out = chain_rows(base, finished), chain_rows(sw, finished), []
    for mode in s["mode"].unique():
        ref = b[(b["mode"] == mode) & (b["side"] == "generator") & (b["variant"] == "base")]
        runs = {"none": b[(b["mode"] == mode) & (b["side"] == "hgwm") & (b["variant"] == "base")]}
        runs.update({v: s[(s["mode"] == mode) & (s["variant"] == v)] for v in s.loc[s["mode"] == mode, "variant"].unique()})
        for v, m in runs.items():
            out += [{"mode": mode, "swapped": v, **r} for r in compare(m, ref, cols, WEEKS)]
    return pd.DataFrame(out)


def reactions(base: pd.DataFrame, re: pd.DataFrame, finished) -> pd.DataFrame:
    """Change in shortfall / backlog when a reaction is switched off, per side."""
    d = chain_rows(pd.concat([base[(base["mode"] == "closed") & (base["variant"] == "base")], re]), finished)
    out = []
    for side in ("generator", "hgwm"):
        x = d[d["side"] == side]
        for v in [v for v in x["variant"].unique() if v != "base"]:
            out += [{"side": side, "variant": v, **r}
                    for r in compare(x[x["variant"] == v], x[x["variant"] == "base"], ["shortfall", "backlog"], WEEKS)]
    return pd.DataFrame(out)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/backlog_diagnosis").resolve()
    finished, base = finished_items(root), load(root, "base")
    if base is None:
        print(f"ERROR: no base runs under {root}", file=sys.stderr)
        return 1
    tables = {"chain": chain(base, finished), "spread": spread(base, finished)}
    for stage, fn in (("swaps", swaps), ("fixes", swaps), ("reactions", reactions)):
        x = load(root, stage)
        if x is not None:
            keys = x[START].drop_duplicates()
            tables[stage] = fn(base.merge(keys, on=START), x, finished)
    for name, t in tables.items():
        t.round(4).to_csv(root / f"{name}.csv", index=False)
        print(f"wrote {root / f'{name}.csv'} ({len(t)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
