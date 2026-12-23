"""Neural-network diagram of HGWM (one frozen copy), with the shape of every tensor and every weight count.

    python scripts/network_diagram.py

Each node type (items, lines, suppliers, demand) has its own lane; every node becomes 16 numbers after
the input layer and keeps 16 through both GNN stages. Weight counts are read from the frozen copy
member_0, and the weight arithmetic is written to network_weights.csv (part, formula, weights).
Writes artifacts/model_card/network.png and network_weights.csv. The inside of one message-passing
layer is drawn by scripts/mp_layer_diagram.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagram_kit import (BLOCK_EDGE, INK, LINEAR_EDGE, LINEAR_FILL, MUTED, TYPE_COLOR, TYPE_NAME,  # noqa: E402
                         arrow, box, dense, neurons, text, vector)
from hgwm.operators.conditions import COND_COLUMNS  # noqa: E402
from hgwm.operators.model import load_operator_model  # noqa: E402

HGWM = ROOT / "artifacts" / "outlook_6g_pretrain_late_only" / "mlp" / "snapshot_full" / "member_0"
FO = ROOT / "artifacts" / "operators_6f_v31_late_only" / "mlp" / "features-only" / "member_0"
OUT = ROOT / "artifacts" / "model_card"
TYPES = ("ns", "res", "sup", "dem")
X = {"ns": 5.0, "res": 9.0, "sup": 13.0, "dem": 17.0}          # lane centres
HIDDEN, CELL = 16, 0.15
HEADS = (("Allocation", "allocation", "share of plan\ngranted"), ("Production", "production", "units started\n/ allocated"),
         ("Yield", "yield_", "good / started"), ("Delay + fill", "lead_time", "5 delay classes\n+ fill"))


def n_weights(module) -> int:
    return sum(p.numel() for p in module.parameters())


def linear_terms(proj) -> str:
    return ", ".join(f"{proj[t].in_features}x{proj[t].out_features}+{proj[t].out_features}" for t in TYPES)


def layer_rows(layer) -> list[tuple[str, str, int]]:
    """Weights of one MultiAggLayer, split into its four kinds of part."""
    n_t, n_e = len(layer.root), len(layer.rel)
    return [("root update (one per node type)", f"{n_t} x (16x16+16)", n_weights(layer.root)),
            ("message, one per relation type", f"{n_e} x 16x16", n_weights(layer.rel)),
            ("combine sum|mean|max, one per relation", f"{n_e} x 48x16", n_weights(layer.combine)),
            ("LayerNorm (one per node type)", f"{n_t} x (16+16)", n_weights(layer.norm))]


def weight_table(m, f) -> pd.DataFrame:
    mem, cond, one = m.memory, m.condition, n_weights(m.memory.layers[0])
    ids = sum(p.numel() for p in mem.identity.values())
    n_nodes = ids // HIDDEN
    rows = [("one message-passing layer", p, fm, w) for p, fm, w in layer_rows(mem.layers[0])]
    rows += [("one message-passing layer", "total", "", one),
             ("stage 1: memory encoder", "input layers (items, lines, suppliers, demand)", linear_terms(mem.proj),
              n_weights(mem.proj)),
             ("stage 1: memory encoder", "node identity vectors", f"{n_nodes} nodes x 16", ids),
             ("stage 1: memory encoder", "message-passing layers", f"{len(mem.layers)} x {one:,}",
              len(mem.layers) * one),
             ("stage 1: memory encoder", "total", "", n_weights(mem)),
             ("stage 2: condition layer", "input layers (z + week t+1 + global)", linear_terms(cond.proj),
              n_weights(cond.proj)),
             ("stage 2: condition layer", "message-passing layers", f"{len(cond.layers)} x {one:,}",
              len(cond.layers) * one),
             ("stage 2: condition layer", "total", "", n_weights(cond)),
             ("after the GNN", "supplier attention", "16x48+48 (Q,K,V), 16x16+16 (out), 16+16 (LayerNorm)",
              n_weights(m.sup_attention)),
             ("after the GNN", "item readout LayerNorm", "32+32", n_weights(m.latent_norm))]
    for name, attr, _ in HEADS:
        net = getattr(m.heads, attr).net
        rows.append(("operator heads", name, f"{net[0].in_features}x32+32, 32x{net[-1].out_features}+"
                                             f"{net[-1].out_features}", n_weights(net)))
    rows += [("operator heads", "total", "", n_weights(m.heads)),
             ("training only", "outlook heads", "", n_weights(m.outlook)),
             ("training only", "auxiliary heads", "", n_weights(m.aux_heads)),
             ("HGWM", "total (one copy)", "", n_weights(m)),
             ("features-only", "operator heads (same four heads, hand-made features)", "", n_weights(f))]
    df = pd.DataFrame(rows, columns=["block", "part", "formula", "weights"])
    stage1 = df[(df.block == "stage 1: memory encoder") & (df.part != "total")].weights.sum()
    assert stage1 == n_weights(mem), "stage 1 parts do not add up"
    return df


def linear_v(ax, xc, y_top, h, w_in, w_out):
    """A fully connected layer drawn top-down: top edge = input width, bottom edge = output width."""
    pts = [(xc - w_in / 2, y_top), (xc + w_in / 2, y_top), (xc + w_out / 2, y_top - h), (xc - w_out / 2, y_top - h)]
    ax.add_patch(Polygon(pts, closed=True, fc=LINEAR_FILL, ec=LINEAR_EDGE, lw=1.0, zorder=3))


def vec16(ax, t, y, label=""):
    v = vector(ax, X[t] - HIDDEN * CELL / 2, y, HIDDEN, CELL, TYPE_COLOR[t])
    if label:
        text(ax, X[t] + HIDDEN * CELL / 2 + 0.12, y, label, fs=7, ha="left")
    return v


def gnn_block(ax, y0, y1, caption):
    box(ax, 3.1, y0, 15.8, y1 - y0, fc="#fafafa", ec=BLOCK_EDGE, z=2)
    text(ax, 11.0, y1 - 0.32, caption, fs=7.3, color=INK, zorder=6)
    ys = [y1 - 1.0 - i * 0.55 for i in range(3)]
    for (t, name), y in zip((("res", "uses line"), ("sup", "supplied by"), ("dem", "serves")), ys):
        arrow(ax, (X["ns"] + 0.15, y), (X[t] - 0.15, y), style="<|-|>", lw=0.8)
        text(ax, (X["ns"] + X[t]) / 2 + (0.0 if t == "res" else 1.2), y + 0.2, name, fs=6.6, color=MUTED)
        for tt in ("ns", t):
            ax.add_patch(Rectangle((X[tt] - 0.12, y - 0.12), 0.24, 0.24, fc=TYPE_COLOR[tt], ec="white", zorder=6))
    yb = ys[-1] - 0.55
    for dx in (-0.7, 0.7):
        ax.add_patch(Rectangle((X["ns"] + dx - 0.12, yb - 0.12), 0.24, 0.24, fc=TYPE_COLOR["ns"], ec="white", zorder=6))
    arrow(ax, (X["ns"] - 0.5, yb), (X["ns"] + 0.5, yb), style="<|-|>", lw=0.8)
    text(ax, X["ns"] + 1.0, yb, "BOM: item to item (parts it uses, parts that use it)", fs=6.6, ha="left", color=MUTED)


def bracket(ax, y0, y1, label):
    ax.plot([19.25, 19.45, 19.45, 19.25], [y1, y1, y0, y0], color=INK, lw=0.8)
    text(ax, 19.75, (y0 + y1) / 2, label, fs=7.5, rotation=90)


def draw_heads(ax, m, y_top):
    box(ax, 3.1, 0.2, 15.8, y_top - 0.2, fc="#fafafa", ec=BLOCK_EDGE, z=1)
    tops = []
    for (name, attr, meaning), t in zip(HEADS, TYPES):
        net, xc = getattr(m.heads, attr).net, X[t]
        n_in, n_out = net[0].in_features, net[-1].out_features
        text(ax, xc, y_top - 0.45, f"{name}: {n_in} - 32 - {n_out}", fs=7.3)
        a = neurons(ax, xc, y_top - 1.15, 8, 0.36, TYPE_COLOR["ns"], horizontal=True)
        hd = neurons(ax, xc, y_top - 2.45, 8, 0.36, LINEAR_EDGE, horizontal=True)
        o = neurons(ax, xc, y_top - 3.65, n_out, 0.36, INK, horizontal=True)
        dense(ax, a, hd)
        dense(ax, hd, o)
        text(ax, xc, y_top - 4.35, meaning, fs=6.8, va="top")
        text(ax, xc, 0.5, f"{n_weights(net):,} weights", fs=6.8, color=MUTED)
        tops.append((xc, y_top + 0.02))
    for dy, s_ in ((1.15, "inputs: the 36\n+ the head's own"), (2.45, "hidden: 32, GELU"), (3.65, "outputs")):
        text(ax, 2.95, y_top - dy, s_, fs=7, ha="right", color=MUTED)
    return tops


def draw_lanes(ax, spec):
    ind, nn_ = spec["in_dims"], spec["n_nodes"]
    for t in TYPES:
        bottom = 6.6 if t == "ns" else (9.2 if t != "dem" else 10.0)
        ax.add_patch(Rectangle((X[t] - 1.75, bottom), 3.5, 25.0 - bottom, fc=TYPE_COLOR[t], alpha=0.07, ec="none",
                               zorder=0))
        ax.add_patch(Rectangle((X[t] - 1.55, 25.33), 0.26, 0.26, fc=TYPE_COLOR[t], ec="none"))
        text(ax, X[t] - 1.18, 25.46, f"{TYPE_NAME[t]} ({nn_[t]} nodes)", fs=8, ha="left")
        box(ax, X[t] - 1.6, 23.75, 3.2, 1.0, f"{ind[t]} features\n+ 4 global = {ind[t] + 4}", fc="white",
            ec=TYPE_COLOR[t], fs=7.3)


def draw_stage1(ax, m, spec):
    nn_ = spec["n_nodes"]
    for t in TYPES:
        p = m.memory.proj[t]
        arrow(ax, (X[t], 23.75), (X[t], 23.5))
        linear_v(ax, X[t], 23.5, 0.75, 0.6 + 2.3 * p.in_features / 65, HIDDEN * CELL * 0.6)
        text(ax, X[t], 22.6, f"{p.in_features} -> 16: {n_weights(p):,}\n+ node ID {nn_[t]}x16: {nn_[t] * 16:,}",
             fs=6.6, va="top")
        arrow(ax, (X[t], 21.85), (X[t], 21.6))
        vec16(ax, t, 21.4, f"x {nn_[t]}")
        arrow(ax, (X[t], 21.2), (X[t], 20.95))
    n, one = len(m.memory.layers), n_weights(m.memory.layers[0])
    gnn_block(ax, 17.55, 20.95, f"{n} message-passing layers: every node gets messages from its neighbours along 8 "
                                f"relation types\nand updates its 16 numbers ({n} x {one:,} = {n * one:,} weights; "
                                f"Figure 3 shows one layer)")
    for t in TYPES:
        arrow(ax, (X[t], 17.55), (X[t], 17.3))
        vec16(ax, t, 17.1, "z_t")


def draw_stage2(ax, m):
    cond = {t: COND_COLUMNS.get(t, ()) for t in TYPES}
    names = {"ns": "(plan, PO qty, forecast,\n4 rationing numbers)", "res": "(known capacity,\nknown outage)",
             "sup": "(quoted lead time)", "dem": ""}
    for t in TYPES:
        p = m.condition.proj[t]
        k = p.in_features - HIDDEN - 4
        arrow(ax, (X[t], 16.9), (X[t], 16.65))
        body = f"z 16 + week t+1: {k}\n{names[t]}\n+ 4 global = {p.in_features}".replace("\n\n", "\n")
        box(ax, X[t] - 1.6, 14.95, 3.2, 1.7, body, fc="white", ec=TYPE_COLOR[t], fs=6.6)
        assert len(cond[t]) + (4 if t == "ns" else 0) == k
        arrow(ax, (X[t], 14.95), (X[t], 14.75))
        linear_v(ax, X[t], 14.75, 0.6, 0.6 + 2.3 * p.in_features / 65, HIDDEN * CELL * 0.6)
        text(ax, X[t], 14.05, f"{p.in_features} -> 16: {n_weights(p):,}, then + z", fs=6.6, va="top")
        arrow(ax, (X[t], 13.65), (X[t], 13.4))
    n, one = len(m.condition.layers), n_weights(m.condition.layers[0])
    gnn_block(ax, 10.0, 13.4, f"{n} more message-passing layers, same kind ({n} x {one:,} = {n * one:,} weights)")
    for t in TYPES:
        arrow(ax, (X[t], 10.0), (X[t], 9.75))
        vec16(ax, t, 9.55, "h")


def draw_readout(ax, m):
    heads = m.sup_attention.attn.num_heads
    box(ax, X["sup"] - 1.6, 7.75, 3.2, 1.25, f"attention, {heads} head,\nover all 12 suppliers\n"
        f"(not graph edges): {n_weights(m.sup_attention):,}", fc=LINEAR_FILL, ec=LINEAR_EDGE, fs=6.6)
    arrow(ax, (X["sup"], 9.35), (X["sup"], 9.0))
    text(ax, X["dem"], 8.6, "not read out:\nreaches items only\nthrough the GNN", fs=6.6, color=MUTED)
    x0 = X["ns"] - 1.6
    vector(ax, x0, 7.75, 32, 0.1, [(16, TYPE_COLOR["ns"]), (16, "#9a9a9a")])
    arrow(ax, (X["ns"], 9.35), (X["ns"] - 0.8, 7.95))
    arrow(ax, (X["res"] - 0.5, 9.4), (X["ns"] + 0.9, 7.95), rad=-0.15)
    arrow(ax, (X["sup"] - 1.6, 8.0), (X["ns"] + 1.6, 7.8), rad=0.0)
    text(ax, X["ns"], 7.4, "item 16 | its line or supplier 16", fs=6.4)
    text(ax, X["res"] - 1.6, 7.05, "then LayerNorm (64 weights), dropout 0.5, + 4 rationing numbers = 36 per item",
         fs=6.6, ha="left")


def row_titles(ax, w):
    rows = [(24.25, "Input, week t"), (23.1, "Input layer\n(+ node identity)"), (21.4, "16 numbers\nper node"),
            (19.25, "GNN stage 1"), (17.1, "z_t: memory\nof week t"), (15.8, "Add week t+1"),
            (14.4, "Input layer\n(+ z residual)"), (11.7, "GNN stage 2"), (9.55, "h: 16 per node"),
            (8.35, "Supplier\nattention"), (7.3, "Item readout"), (5.35, "Operator heads\n(one set per item)")]
    for y, s in rows:
        text(ax, 0.15, y, s, fs=7.6, ha="left", fontweight="bold" if "GNN" in s or "heads" in s else "normal")
    bracket(ax, 17.55, 24.9, f"Stage 1 (memory encoder): {w['s1']:,} weights")
    bracket(ax, 10.0, 16.65, f"Stage 2 (condition layer): {w['s2']:,}")
    bracket(ax, 0.2, 5.8, f"Stage 3 heads: {w['h']:,}")


def draw(m, spec, table):
    tot = table[table.part.str.startswith("total")].set_index("block").weights
    w = {"s1": tot["stage 1: memory encoder"], "s2": tot["stage 2: condition layer"], "h": tot["operator heads"]}
    fig, ax = plt.subplots(figsize=(8, 10.4))
    ax.set_xlim(0, 20.2)
    ax.set_ylim(0, 26.0)
    ax.axis("off")
    draw_lanes(ax, spec)
    draw_stage1(ax, m, spec)
    draw_stage2(ax, m)
    draw_readout(ax, m)
    for top in draw_heads(ax, m, 5.7):
        arrow(ax, (X["ns"], 6.85), top, rad=0.0, color="#555555", lw=0.7)
    row_titles(ax, w)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT / "network.png", dpi=220)


def main() -> int:
    m, spec = load_operator_model(HGWM)
    f, _ = load_operator_model(FO)
    table = weight_table(m, f)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "network_weights.csv", index=False)
    draw(m, spec, table)
    print(table.to_string(index=False))
    print(f"Wrote {OUT / 'network.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
