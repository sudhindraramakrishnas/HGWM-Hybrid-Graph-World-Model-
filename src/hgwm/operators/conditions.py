"""Phase 6F.2: what stage 2 of the world encoder reads, and the encoder's own targets.

For the graph row of state week w (close of w), the CONDITIONS are week k = w+1's plan and the
exogenous values known at its start:
    items     plan (planned starts, made items), po_qty (orders placed, bought), forecast (pumps)
    lines     known capacity, known outage share (planned capacity: no unannounced outages)
    suppliers quoted lead time
    global    week k's freight, fuel and prices (the graph's global series one week on)
The AUX targets (D1) are what week k realised, for the encoder's own loss:
    items     on hand at the close of k; short in k (pumps: backlog added; made: plan cut;
              bought: a late arrival); binding (the item cut someone's plan in k)
    lines     utilisation in k
    suppliers late share of the orders received in k..k+3 (NaN when none arrived)
The last state week has no week k: its conditions are 0 and its targets NaN.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hgwm.data.loader import PilotDataset
from hgwm.graph.schema import NS, RES, SUP, NetworkSchema
from hgwm.graph.snapshots import GraphTensors
from hgwm.operators.known import KnownTables

COND_COLUMNS = {NS: ("plan", "po_qty", "forecast"), RES: ("known_capacity", "known_outage"), SUP: ("quoted_lt",)}
AUX_COLUMNS = {NS: ("on_hand", "short", "binding"), RES: ("utilization",), SUP: ("late_share",)}
AUX_KIND = {"on_hand": "level", "short": "flag", "binding": "flag", "utilization": "level", "late_share": "level"}
LATE_WINDOW = 4


@dataclass(frozen=True)
class ConditionArrays:
    cond: dict[str, np.ndarray]     # node type -> [T, n, C] raw units, row = state week w (values of w+1)
    cond_global: np.ndarray         # [T, G] raw graph-level series of week w+1
    aux: dict[str, np.ndarray]      # node type -> [T, n, A], NaN = no target


def build_conditions(ds: PilotDataset, tensors: GraphTensors, schema: NetworkSchema,
                     known: KnownTables | None = None) -> ConditionArrays:
    known = known or KnownTables.from_dataset(ds)
    weeks = np.asarray(tensors.weeks)
    nxt = weeks + 1
    keys = {t: [n[len(schema.node_types[t].id_prefix):] for n in tensors.node_ids[t]] for t in (NS, RES, SUP)}
    alloc = ds.table("tx_allocation")
    po = ds.table("tx_purchase_orders")
    dem = ds.table("tx_demand")
    cond = {
        NS: np.stack([_grid(alloc, "week", "sku", "requested", nxt, keys[NS]),
                      _grid(po, "week_placed", "sku", "qty_ordered", nxt, keys[NS]),
                      _grid(dem, "week", "sku", "forecast", nxt, keys[NS])], axis=-1),
        RES: np.stack([_grid(known.capacity, "week", "line", "known_capacity", nxt, keys[RES]),
                       _grid(known.capacity, "week", "line", "known_outage_share", nxt, keys[RES])], axis=-1),
        SUP: _grid(ds.table("tx_supplier_quotes"), "week", "supplier", "quoted_lt_wk", nxt, keys[SUP])[..., None],
    }
    g = np.zeros_like(np.asarray(tensors.global_x, dtype=np.float64))
    g[:-1] = np.asarray(tensors.global_x, dtype=np.float64)[1:]
    return ConditionArrays(cond, g, _aux(ds, nxt, keys))


def _grid(df: pd.DataFrame, week: str, key: str, value: str, weeks: np.ndarray, keys: list[str],
          fill: float = 0.0) -> np.ndarray:
    if df.empty:
        return np.full((len(weeks), len(keys)), fill)
    wide = df.pivot_table(index=week, columns=key, values=value, aggfunc="sum")
    return wide.reindex(index=weeks, columns=keys).fillna(fill).to_numpy(np.float64)


def _aux(ds: PilotDataset, weeks: np.ndarray, keys: dict[str, list[str]]) -> dict[str, np.ndarray]:
    last = int(max(ds.weeks))
    valid = (weeks <= last)[:, None]
    skus = ds.table("mdm_skus").set_index("sku")
    finished = np.array([skus.at[k, "type"] == "finished" for k in keys[NS]])
    bought = np.array([skus.at[k, "make_or_buy"] == "buy" for k in keys[NS]])
    on_hand = _grid(ds.table("tx_ledger"), "week", "sku", "closing", weeks, keys[NS])
    new_bl = _grid(ds.table("tx_backlog"), "week", "sku", "new_backlog", weeks, keys[NS])
    alloc = ds.table("tx_allocation")
    cut = _grid(alloc.assign(cut=alloc["requested"] - alloc["allocated"]), "week", "sku", "cut", weeks, keys[NS])
    gr = ds.table("tx_goods_receipts")
    late_qty = _grid(gr[gr["week_received"] > gr["promised_week"]], "week_received", "sku", "qty_received",
                     weeks, keys[NS])
    short = np.where(finished, new_bl, np.where(bought, late_qty, cut)) > 0
    lim = alloc[alloc["limiting_material"].fillna("").ne("") & alloc["limiting_material"].ne("capacity")]
    binding = _grid(lim.assign(one=1.0), "week", "limiting_material", "one", weeks, keys[NS]) > 0
    ns = np.stack([on_hand, short.astype(float), binding.astype(float)], axis=-1)

    cap = ds.table("tx_capacity")
    avail = cap["available_capacity"] if "available_capacity" in cap else cap["nominal_capacity"]
    util = _grid(cap.assign(u=(cap["used"] / avail.where(avail > 0)).fillna(1.0)), "week", "line", "u", weeks, keys[RES])

    g = gr.assign(n=1.0, late=(gr["week_received"] > gr["promised_week"]).astype(float))
    n_rec = _grid(g, "week_received", "supplier", "n", np.arange(1, last + LATE_WINDOW + 2), keys[SUP])
    n_late = _grid(g, "week_received", "supplier", "late", np.arange(1, last + LATE_WINDOW + 2), keys[SUP])
    share = np.full((len(weeks), len(keys[SUP])), np.nan)
    for i, k in enumerate(weeks):
        if k > last:
            continue
        rows = slice(k - 1, min(k - 1 + LATE_WINDOW, last))
        n, late = n_rec[rows].sum(0), n_late[rows].sum(0)
        share[i] = np.where(n > 0, late / np.maximum(n, 1), np.nan)
    out = {NS: ns, RES: util[..., None], SUP: share[..., None]}
    return {t: np.where(valid[..., None], v, np.nan) for t, v in out.items()}


# --------------------------------------------------------------------------- scaling + graph bank

LOG_COLUMNS = {"plan", "po_qty", "forecast", "known_capacity", "on_hand"}   # quantities: log1p first


@dataclass(frozen=True)
class ConditionScaler:
    """Per column: optional log1p, then standardise with fit-row statistics (aux flags / shares raw)."""
    stats: dict[str, list[tuple[str, bool, float, float]]]     # key -> [(column, log, mean, std)]

    @staticmethod
    def fit(arrays: list[ConditionArrays], rows: list[np.ndarray]) -> "ConditionScaler":
        """`rows[i]` = boolean [T] mask of the fit rows of arrays[i] (training datasets, train weeks)."""
        stats: dict[str, list] = {}
        groups = {f"cond:{t}": (lambda a, t=t: a.cond[t], COND_COLUMNS[t]) for t in COND_COLUMNS}
        groups["aux:" + NS] = (lambda a: a.aux[NS], AUX_COLUMNS[NS])
        for key, (get, cols) in groups.items():
            vals = np.concatenate([get(a)[m].reshape(-1, len(cols)) for a, m in zip(arrays, rows)])
            out = []
            for j, c in enumerate(cols):
                v = vals[:, j][np.isfinite(vals[:, j])]
                log = c in LOG_COLUMNS
                v = np.log1p(np.maximum(v, 0)) if log else v
                scale = key.startswith("cond") or c == "on_hand"
                mean, std = (float(v.mean()), float(v.std()) or 1.0) if scale and v.size else (0.0, 1.0)
                out.append((c, log, mean, std))
            stats[key] = out
        return ConditionScaler(stats)

    def _apply(self, key: str, x: np.ndarray) -> np.ndarray:
        out = np.array(x, dtype=np.float64)
        for j, (_, log, mean, std) in enumerate(self.stats[key]):
            v = np.log1p(np.maximum(out[..., j], 0)) if log else out[..., j]
            out[..., j] = (v - mean) / std
        return out.astype(np.float32)

    def cond(self, t: str, x: np.ndarray) -> np.ndarray:
        return self._apply(f"cond:{t}", x)

    def aux(self, t: str, x: np.ndarray) -> np.ndarray:
        return self._apply(f"aux:{t}", x) if f"aux:{t}" in self.stats else np.asarray(x, dtype=np.float32)

    def save(self, path) -> None:
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps({k: [list(s) for s in v] for k, v in self.stats.items()}, indent=2),
                              encoding="utf-8")

    @staticmethod
    def load(path) -> "ConditionScaler":
        import json
        from pathlib import Path
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return ConditionScaler({k: [tuple(s) for s in v] for k, v in raw.items()})


def attach_world(bank, arrays: dict, scaler: ConditionScaler, global_scale, edge_attr):
    """GraphBank + conditions, aux targets and BOM edge weights for the world encoder.

    `arrays` = dataset name -> ConditionArrays (in bank.names order); `global_scale(x)` scales the
    graph-level series exactly as the state's global_x is scaled; `edge_attr` = one graph's edge
    attributes (GraphTensors.edge_attr)."""
    import torch
    from dataclasses import replace as _replace

    from hgwm.encoder.world import edge_weights
    names = list(bank.names)
    cond = {t: torch.from_numpy(np.concatenate([scaler.cond(t, arrays[n].cond[t]) for n in names]))
            for t in COND_COLUMNS}
    g = torch.from_numpy(np.concatenate([global_scale(arrays[n].cond_global) for n in names]).astype(np.float32))
    aux = {t: torch.from_numpy(np.concatenate([scaler.aux(t, arrays[n].aux[t]) for n in names]).astype(np.float32))
           for t in AUX_COLUMNS}
    return _replace(bank, edge_weight=edge_weights({e: edge_attr[e] for e in bank.edge_index}),
                    cond=cond, cond_global=g, aux=aux)


def physics_bank(allocation: pd.DataFrame, bank, net):
    """GraphBank + the fixed rationing arithmetic per (dataset, state week, made item): the
    allocation table's proportional share, material cover, demand share and capacity cover for week
    k = w+1 (allocation_features on that week's plans, available stock and planned capacity), covers
    capped at 3; 0 for bought items and weeks without a plan."""
    import torch
    from dataclasses import replace as _replace

    from hgwm.encoder.world import PHYSICS, PHYSICS_CAP
    phys = np.zeros((bank.n_graphs, len(net.skus), len(PHYSICS)), dtype=np.float32)
    ds_index = {n: i for i, n in enumerate(bank.names)}
    df = allocation[allocation["dataset"].isin(ds_index)]
    rows = bank.rows(df["dataset"].map(ds_index).to_numpy(), df["week"].to_numpy() - 1)
    pos = df["sku"].map({s: i for i, s in enumerate(net.skus)}).to_numpy()
    phys[rows, pos] = np.clip(df[list(PHYSICS)].to_numpy(np.float64), 0.0, PHYSICS_CAP)
    return _replace(bank, phys=torch.from_numpy(phys))
