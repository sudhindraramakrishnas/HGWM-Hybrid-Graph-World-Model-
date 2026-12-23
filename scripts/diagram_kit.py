"""Small matplotlib helpers shared by the network diagrams (no extra installs)."""
from __future__ import annotations

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

INK, MUTED = "#333333", "#6b6b6b"
BLOCK_FILL, BLOCK_EDGE = "#f3f3f3", "#9a9a9a"
LINEAR_FILL, LINEAR_EDGE = "#ECECFF", "#9370DB"
# categorical slots 1-4 of the validated default palette, one per node type
TYPE_COLOR = {"ns": "#257de0", "res": "#f47230", "sup": "#00b894", "dem": "#f2a600"}
TYPE_NAME = {"ns": "Items", "res": "Lines", "sup": "Suppliers", "dem": "Demand"}


def text(ax, x, y, s, fs=7.5, ha="center", va="center", color=INK, **kw):
    return ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, linespacing=1.3, **kw)


def box(ax, x, y, w, h, s="", fc=BLOCK_FILL, ec=BLOCK_EDGE, fs=7.5, dashed=False, round_=0.12, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=fc, ec=ec,
                                lw=1.0, ls="--" if dashed else "-", zorder=z))
    if s:
        text(ax, x + w / 2, y + h / 2, s, fs=fs, zorder=z + 1)
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}


def linear(ax, x, yc, w, h_in, h_out, z=3):
    """A fully connected layer drawn as a trapezoid: left edge = input width, right edge = output width."""
    pts = [(x, yc - h_in / 2), (x + w, yc - h_out / 2), (x + w, yc + h_out / 2), (x, yc + h_in / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=LINEAR_FILL, ec=LINEAR_EDGE, lw=1.0, zorder=z))
    return {"l": (x, yc), "r": (x + w, yc)}


def vector(ax, x, yc, n, cell, colors, h=0.34, z=3):
    """A vector of n numbers drawn as n cells; colors is one color or a list of (count, color)."""
    segs = [(n, colors)] if isinstance(colors, str) else colors
    i = 0
    for count, c in segs:
        for _ in range(count):
            ax.add_patch(Rectangle((x + i * cell, yc - h / 2), cell, h, fc=c, ec="white", lw=0.4, zorder=z))
            i += 1
    return {"l": (x, yc), "r": (x + n * cell, yc), "t": (x + n * cell / 2, yc + h / 2),
            "b": (x + n * cell / 2, yc - h / 2)}


def arrow(ax, a, b, dotted=False, rad=0.0, color=INK, lw=0.9, z=4, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, lw=lw, color=color, zorder=z,
                                 linestyle=(0, (2, 2)) if dotted else "-", connectionstyle=f"arc3,rad={rad}"))


def neurons(ax, xc, yc, k, gap, color, r=0.11, z=5, horizontal=False):
    """k neuron circles centred on (xc, yc), in a column (or a row); returns their centres."""
    offs = [(i - (k - 1) / 2) * gap for i in range(k)]
    pts = [(xc + o, yc) if horizontal else (xc, yc + o) for o in offs]
    for p in pts:
        ax.add_patch(Circle(p, r, fc="white", ec=color, lw=1.0, zorder=z))
    return pts


def dense(ax, left, right, color="#b9b9b9"):
    for a in left:
        for b in right:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.35, zorder=4)
