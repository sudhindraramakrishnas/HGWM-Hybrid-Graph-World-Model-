"""Plain-language overview of the HGWM network in five steps, for first-time readers.

    python scripts/overview_diagram.py

No numbers are read here: the detailed figures (scripts/network_diagram.py, mp_layer_diagram.py) carry the
shapes and weight counts. Writes artifacts/model_card/overview.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diagram_kit import INK, LINEAR_EDGE, LINEAR_FILL, MUTED, TYPE_COLOR, arrow, box, text  # noqa: E402

OUT = ROOT / "artifacts" / "model_card"
W, GAP, Y0, H = 3.45, 0.55, 2.0, 4.0
STEPS = (("1. Read the plant", ""),
         ("2. Describe each part", "Each part's data for this\nweek becomes a list of\n16 numbers, plus a learned\ntag (same every week)\nthat tells parts apart"),
         ("3. Learn from links", "Each part updates its\nnumbers using the parts it\nis linked to: parts in its\nBOM, its line, its supplier,\nits customers' demand.\nDone 3 times."),
         ("4. Add next week", "Join next week's plan and\nthe policy's decisions,\nthen learn from\nneighbours again,\n2 more times"),
         ("5. Predict per item", "Four small networks:\nmaterial granted\nproduction started\ngood output (yield)\nsupplier delay"))


def mini_graph(ax, x0, y0):
    pos = {"i1": (0.9, 1.9), "i2": (1.7, 1.3), "i3": (2.5, 1.9), "l": (0.9, 0.5), "s": (2.5, 0.5), "d": (1.7, 2.7)}
    kind = {"i1": "ns", "i2": "ns", "i3": "ns", "l": "res", "s": "sup", "d": "dem"}
    for a, b in (("i1", "i2"), ("i3", "i2"), ("i1", "l"), ("i2", "l"), ("i3", "s"), ("i1", "d"), ("i3", "d")):
        ax.plot([x0 + pos[a][0], x0 + pos[b][0]], [y0 + pos[a][1], y0 + pos[b][1]], color="#9a9a9a", lw=0.9,
                zorder=3)
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x0 + x, y0 + y), 0.2, fc=TYPE_COLOR[kind[n]], ec="white", lw=1.0, zorder=4))


def legend(ax, x, y):
    for i, (t, name) in enumerate((("ns", "item"), ("res", "line"), ("sup", "supplier"), ("dem", "demand"))):
        xx = x + (i % 2) * 1.55
        yy = y - (i // 2) * 0.38
        ax.add_patch(Circle((xx, yy), 0.11, fc=TYPE_COLOR[t], ec="none", zorder=4))
        text(ax, xx + 0.2, yy, name, fs=6.8, ha="left")


def main() -> int:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    xs = [0.1 + i * (W + GAP) for i in range(5)]
    for i, (x, (title, body)) in enumerate(zip(xs, STEPS)):
        gnn = i in (2, 3)
        box(ax, x, Y0, W, H, fc=LINEAR_FILL if gnn else "#f6f6f6", ec=LINEAR_EDGE if gnn else "#9a9a9a")
        text(ax, x + W / 2, Y0 + H - 0.4, title, fs=7.5, fontweight="bold")
        if body:
            text(ax, x + W / 2, Y0 + H - 0.75, body, fs=7, va="top")
        if i < 4:
            arrow(ax, (x + W + 0.05, Y0 + H / 2), (x + W + GAP - 0.05, Y0 + H / 2), lw=1.1)
    mini_graph(ax, xs[0], Y0 + 0.6)
    legend(ax, xs[0] + 0.35, Y0 + 0.5)
    for x, label in ((xs[0], "this week's state:\nstock, orders, backlog, ..."),
                     (xs[3], "the policy's decisions\nfor next week")):
        text(ax, x + W / 2, 7.95, label, fs=7, color=INK)
        arrow(ax, (x + W / 2, 7.45), (x + W / 2, Y0 + H + 0.05), lw=1.1)
    for x0, x1, label in ((xs[2], xs[3] + W, "graph neural network (GNN)"), (xs[4], xs[4] + W, "small networks (MLPs)")):
        ax.plot([x0, x0, x1, x1], [1.75, 1.55, 1.55, 1.75], color=INK, lw=0.8)
        text(ax, (x0 + x1) / 2, 1.25, label, fs=7.3)
    text(ax, 10.0, 0.4, "One pass = one week. The predictions go into fixed plant bookkeeping, which gives next "
         "week's state; 13 passes simulate a quarter under any policy.", fs=7, color=MUTED)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(OUT / "overview.png", dpi=220)
    print(f"Wrote {OUT / 'overview.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
