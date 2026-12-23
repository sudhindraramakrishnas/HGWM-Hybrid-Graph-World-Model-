"""Learning curves of a model's copies: train vs validation loss per epoch, total and per head.

    python scripts/plot_learning_curves.py artifacts/_curves/operators_6f_v31/mlp/features-only "Features-only"

Reads member_k/history.json (written by world_encoder.py / outlook_6g.py with --curves) and writes,
next to the members: learning_curves.csv (one row per copy x epoch x split x head) and two PNGs:
  learning_curves_total.png  one panel per copy: train and validation loss, best epoch marked
  learning_curves_heads.png  one panel per head: mean over copies, band = lowest to highest copy

Losses are relative to each head's simple baseline (1.0 = no better than the baseline; lower is
better), as the training reports them. "Total" = the sum of the operator heads on both splits (the
encoder's own and the outlook losses are left out so train and validation compare like for like).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HEADS = ("allocation", "production", "yield", "delay", "fill")
TRAIN_C, VAL_C = "#257de0", "#f47230"          # categorical slots 1-2 (validated default palette)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ZOOM_FROM = 10                                  # y-axis fitted to epochs >= this (the first ones are far above)


def _zoom(ax, values) -> None:
    lo, hi = float(values.min()), float(values.max())
    pad = 0.08 * (hi - lo or 1.0)
    ax.set_ylim(lo - pad, hi + pad)


def load(model_dir: Path) -> pd.DataFrame:
    rows = []
    for member in sorted(model_dir.glob("member_*"), key=lambda p: int(p.name.split("_")[1])):
        f = member / "history.json"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: retrain with --curves")
        hist = json.loads(f.read_text(encoding="utf-8"))
        hist = hist["finetune"] if isinstance(hist, dict) else hist
        best = json.loads((member / "model.json").read_text(encoding="utf-8"))["best_epoch"]
        k = int(member.name.split("_")[1])
        for h in hist:
            for split in ("train", "val"):
                vals = {head: h.get(f"{split}_{head}") for head in HEADS}
                if any(v is None for v in vals.values()):
                    continue
                vals["total"] = sum(vals.values())
                rows += [{"copy": k, "best_epoch": best, "epoch": h["epoch"], "split": split, "head": head,
                          "loss": float(v)} for head, v in vals.items()]
    if not rows:
        raise ValueError(f"no curves under {model_dir}")
    return pd.DataFrame(rows)


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_total(df: pd.DataFrame, title: str, path: Path) -> None:
    copies = sorted(df["copy"].unique())
    tot = df[df["head"] == "total"]
    fig, axes = plt.subplots(1, len(copies), figsize=(3.1 * len(copies), 3.2), sharey=True)
    axes = [axes] if len(copies) == 1 else axes
    tail = tot[tot["epoch"] >= ZOOM_FROM]["loss"]
    hi = float(tail.max())
    for ax, k in zip(axes, copies):
        d = tot[tot["copy"] == k]
        best = int(d["best_epoch"].iloc[0])
        for split, color, name in (("train", TRAIN_C, "Train"), ("val", VAL_C, "Validation")):
            s = d[d["split"] == split].sort_values("epoch")
            ax.plot(s["epoch"], s["loss"], color=color, linewidth=2, label=name)
        ax.axvline(best, color=MUTED, linewidth=1, linestyle="--")
        vbest = d[(d["split"] == "val") & (d["epoch"] == best)]["loss"]
        ax.text(best, hi, f" best epoch {best}\n val {vbest.iloc[0]:.3f}" if len(vbest) else f" best {best}",
                color=TEXT, fontsize=7.5, va="top")
        ax.set_title(f"Copy {k}", color=TEXT, fontsize=10)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=8)
        _zoom(ax, tail)
        _style(ax)
    axes[0].set_ylabel("Loss, sum of 5 heads\n(relative to baseline; lower is better)", color=MUTED, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle(f"{title}: train vs validation loss per copy (y fitted from epoch {ZOOM_FROM})", color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_heads(df: pd.DataFrame, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(HEADS), figsize=(3.1 * len(HEADS), 3.2))
    last = int(df.groupby("copy")["epoch"].max().min())          # every copy still running
    for ax, head in zip(axes, HEADS):
        d = df[(df["head"] == head) & (df["epoch"] <= last)]
        for split, color, name in (("train", TRAIN_C, "Train"), ("val", VAL_C, "Validation")):
            g = d[d["split"] == split].groupby("epoch")["loss"]
            m, lo, hi = g.mean(), g.min(), g.max()
            ax.fill_between(m.index, lo, hi, color=color, alpha=0.18, linewidth=0)
            ax.plot(m.index, m.values, color=color, linewidth=2, label=name)
        ax.axhline(1.0, color=MUTED, linewidth=1, linestyle=":")
        ax.text(last, 1.0, "baseline ", color=MUTED, fontsize=7, va="bottom", ha="right")
        tail = d[d["epoch"] >= ZOOM_FROM].groupby(["split", "epoch"])["loss"]
        _zoom(ax, pd.concat([tail.min(), tail.max(), pd.Series([1.0])]))
        ax.set_title(head.capitalize(), color=TEXT, fontsize=10)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=8)
        _style(ax)
    axes[0].set_ylabel("Loss relative to baseline\n(lower is better)", color=MUTED, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title}: loss per head (line = mean of copies, band = lowest to highest copy; "
                 f"epochs 1-{last}, all copies running; y fitted from epoch {ZOOM_FROM})", color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_pretrain(model_dir: Path, title: str, path: Path) -> bool:
    """HGWM only: the encoder's pre-training (predict next week's state), one panel per copy."""
    runs = []
    for member in sorted(model_dir.glob("member_*"), key=lambda p: int(p.name.split("_")[1])):
        hist = json.loads((member / "history.json").read_text(encoding="utf-8"))
        if isinstance(hist, dict) and hist.get("pretrain"):
            runs.append((int(member.name.split("_")[1]), pd.DataFrame(hist["pretrain"])))
    if not runs:
        return False
    fig, axes = plt.subplots(1, len(runs), figsize=(3.1 * len(runs), 3.2), sharey=True)
    axes = [axes] if len(runs) == 1 else axes
    tail = pd.concat([d[d["epoch"] >= ZOOM_FROM][["train", "validation"]].stack() for _, d in runs])
    for ax, (k, d) in zip(axes, runs):
        ax.plot(d["epoch"], d["train"], color=TRAIN_C, linewidth=2, label="Train")
        ax.plot(d["epoch"], d["validation"], color=VAL_C, linewidth=2, label="Validation")
        best = int(d.loc[d["validation"].idxmin(), "epoch"])
        ax.axvline(best, color=MUTED, linewidth=1, linestyle="--")
        ax.text(best, float(tail.max()), f" best epoch {best}", color=TEXT, fontsize=7.5, va="top")
        ax.set_title(f"Copy {k}", color=TEXT, fontsize=10)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=8)
        _zoom(ax, tail)
        _style(ax)
    axes[0].set_ylabel("Next-week state loss\n(lower is better)", color=MUTED, fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title}: encoder pre-training per copy (y fitted from epoch {ZOOM_FROM})", color=TEXT,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return True


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 1
    model_dir, title = Path(argv[0]), argv[1]
    df = load(model_dir)
    df.to_csv(model_dir / "learning_curves.csv", index=False)
    plot_total(df, title, model_dir / "learning_curves_total.png")
    plot_heads(df, title, model_dir / "learning_curves_heads.png")
    plot_pretrain(model_dir, title, model_dir / "learning_curves_pretrain.png")
    print(f"Wrote learning_curves.csv and two PNGs to {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
