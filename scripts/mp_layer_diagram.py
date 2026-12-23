"""Inside one HGWM message-passing layer, drawn for one item node, with the weight arithmetic.

    python scripts/mp_layer_diagram.py      (run scripts/network_diagram.py first)

Code: src/hgwm/encoder/world.py, MultiAggLayer. An item receives along 5 of the 8 relation types; lines,
suppliers and demand nodes receive along one each. The weight counts come from
artifacts/model_card/network_weights.csv. Writes artifacts/model_card/mp_layer.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagram_kit import (BLOCK_EDGE, INK, LINEAR_EDGE, LINEAR_FILL, MUTED, TYPE_COLOR, arrow, box,  # noqa: E402
                         text, vector)

OUT = ROOT / "artifacts" / "model_card"
# (label, relation key in the code, source node type, neighbours drawn)
INCOMING = (("parts it uses (BOM)", "ns__component_of__ns", "ns", 3),
            ("parts that use it (BOM)", "ns__has_component__ns", "ns", 2),
            ("its line", "res__consumed_by__ns", "res", 1),
            ("its supplier", "sup__supplies__ns", "sup", 1),
            ("demand it serves", "dem__served_by__ns", "dem", 1))
AGG = [(16, "#4d4d4d"), (16, "#8c8c8c"), (16, "#c4c4c4")]      # sum | mean | max
PLUS = (13.4, 7.0)


def plus(ax, xy):
    ax.add_patch(Circle(xy, 0.3, fc="white", ec=INK, lw=1.0, zorder=5))
    text(ax, xy[0], xy[1], "+", fs=11, zorder=6)


def neighbours(ax, y, t, k):
    for i in reversed(range(k)):          # back copies up and to the right, drawn first
        vector(ax, 3.3 + 0.15 * i, y + 0.15 * i, 16, 0.1, TYPE_COLOR[t], h=0.26, z=3 + k - i)
    if k > 1:
        text(ax, 3.3 + 0.8 + 0.15 * k, y + 0.15 * k + 0.3, f"one per neighbour", fs=6.2, color=MUTED)
    return (4.9, y)


def relation_row(ax, y, label, key, t, k, first):
    text(ax, 0.1, y + 0.12, label, fs=7.5, ha="left")
    text(ax, 0.1, y - 0.3, key, fs=5.8, ha="left", color=MUTED)
    end = neighbours(ax, y, t, k)
    arrow(ax, end, (5.6, y))
    box(ax, 5.6, y - 0.4, 1.7, 0.8, "message\n16x16: 256", fc=LINEAR_FILL, ec=LINEAR_EDGE, fs=6.8)
    arrow(ax, (7.3, y), (7.7, y))
    vector(ax, 7.7, y, 48, 0.05, AGG, h=0.3)
    if first:
        text(ax, 8.9, y + 0.55, "sum* | mean | max = 48", fs=6.8)
    arrow(ax, (10.1, y), (10.5, y))
    box(ax, 10.5, y - 0.4, 1.75, 0.8, "combine\n48x16: 768", fc=LINEAR_FILL, ec=LINEAR_EDGE, fs=6.8)
    arrow(ax, (12.25, y), (PLUS[0] - 0.25, PLUS[1] + (y - PLUS[1]) * 0.08), lw=0.8)


def arithmetic(ax, w):
    one = w[w.block == "one message-passing layer"].set_index("part")
    s1 = w[w.block == "stage 1: memory encoder"].set_index("part").weights
    s2 = w[w.block == "stage 2: condition layer"].set_index("part").weights
    parts = " + ".join(f"{r.formula} ({r.weights:,})" for r in one.drop("total").itertuples())
    lines = [f"One layer, all 4 node types and all 8 relation types: {parts.replace('x (', 'x(')}",
             f"= {one.weights['total']:,} weights per layer (root update, message, combine, LayerNorm)",
             f"Stage 1 = input layers {s1.iloc[0]:,} + node identity {s1.iloc[1]:,} + 3 layers x "
             f"{one.weights['total']:,} = {s1['total']:,}",
             f"Stage 2 = input layers {s2.iloc[0]:,} + 2 layers x {one.weights['total']:,} = {s2['total']:,}"]
    box(ax, 0.1, 0.15, 19.8, 2.35, fc="#fafafa", ec=BLOCK_EDGE)
    for i, s in enumerate(lines):
        text(ax, 0.35, 2.15 - i * 0.5, s, fs=7.2, ha="left", fontweight="bold" if i >= 2 else "normal")


def main() -> int:
    w = pd.read_csv(OUT / "network_weights.csv")
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 13.5)
    ax.axis("off")
    text(ax, 0.1, 13.1, "One message-passing layer, shown for one item node (16 numbers in, 16 out)", fs=8.5,
         ha="left", fontweight="bold")
    y0 = 11.6
    text(ax, 0.1, y0 + 0.12, "the item itself", fs=7.5, ha="left")
    vector(ax, 3.3, y0, 16, 0.1, TYPE_COLOR["ns"], h=0.26)
    arrow(ax, (4.9, y0), (5.6, y0))
    box(ax, 5.6, y0 - 0.4, 6.65, 0.8, "root update 16x16 + bias: 272 (one per node type)", fc=LINEAR_FILL,
        ec=LINEAR_EDGE, fs=6.8)
    arrow(ax, (12.25, y0), (PLUS[0] - 0.12, PLUS[1] + 0.27), lw=0.8)
    for i, (label, key, t, k) in enumerate(INCOMING):
        relation_row(ax, 10.1 - i * 1.5, label, key, t, k, i == 0)
    plus(ax, PLUS)
    arrow(ax, (PLUS[0] + 0.3, PLUS[1]), (14.1, PLUS[1]))
    box(ax, 14.1, PLUS[1] - 0.55, 2.4, 1.1, "ReLU, LayerNorm\n(32), dropout 0.3", fc=LINEAR_FILL, ec=LINEAR_EDGE,
        fs=6.8)
    res = (17.2, PLUS[1])
    arrow(ax, (16.5, PLUS[1]), (res[0] - 0.3, PLUS[1]))
    plus(ax, res)
    ax.plot([4.1, 4.1, res[0], res[0]], [y0 + 0.13, 12.45, 12.45, res[1] + 0.3], color=MUTED, lw=0.8,
            ls=(0, (2, 2)), zorder=1)
    text(ax, 10.6, 12.65, "residual: the item's own 16 numbers are added back", fs=6.6, color=MUTED)
    arrow(ax, (res[0] + 0.3, res[1]), (17.85, res[1]))
    vector(ax, 17.85, res[1], 16, 0.12, TYPE_COLOR["ns"], h=0.3)
    text(ax, 18.8, res[1] - 0.55, "new item h (16)", fs=7)
    text(ax, 13.6, 3.0, "* the sum is weighted by BOM quantity on BOM edges (1 on other edges); "
         "mean and max are not weighted", fs=6.4, color=MUTED)
    arithmetic(ax, w)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT / "mp_layer.png", dpi=220)
    print(f"Wrote {OUT / 'mp_layer.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
