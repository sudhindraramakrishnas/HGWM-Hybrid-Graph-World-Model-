"""Report section 3.2: each operator head's loss per epoch, train and validation.

    python scripts/operator_metrics_plots.py

Reads the curve re-runs in artifacts/_curves (same settings, data and seeds as the frozen copies; see
scripts/training_curves.py). Writes artifacts/model_card/operator_curves.csv (model, copy, best_epoch,
epoch, split, head, loss) and operator_curves.png. The loss is relative to the baseline (1.0 = baseline).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
OUT = A / "model_card"

MODELS = {"hgwm": "HGWM", "features_only": "Features-only"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DPI = 220
CURVES = A / "_curves"
RUNS = {"hgwm": (CURVES / "outlook_6g_pretrain" / "mlp" / "snapshot_full", "finetune"),
        "features_only": (CURVES / "operators_6f_v31" / "mlp" / "features-only", None)}
CURVE_HEADS = [("allocation", "Allocation"), ("production", "Production"), ("yield", "Yield"),
               ("fill", "Fill"), ("delay", "Supplier delay")]
SPLIT_COLORS = {"train": "#257de0", "validation": "#f47230"}   # same as 3.4


def curve_rows() -> pd.DataFrame:
    rows = []
    for model, (folder, stage) in RUNS.items():
        members = sorted(folder.glob("member_*"))
        if not members:
            raise SystemExit(f"no curve re-runs in {folder}")
        for member in members:
            k = int(member.name.split("_")[1])
            h = json.loads((member / "history.json").read_text(encoding="utf-8"))
            best = json.loads((member / "model.json").read_text(encoding="utf-8"))["best_epoch"]
            for r in (h[stage] if stage else h):
                for split, pre in (("train", "train_"), ("validation", "val_")):
                    for head, _ in CURVE_HEADS:
                        if pre + head in r:
                            rows.append({"model": model, "copy": k, "best_epoch": best, "epoch": r["epoch"],
                                         "split": split, "head": head, "loss": r[pre + head]})
    return pd.DataFrame(rows)


def curves_figure(c: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.9), sharey=True)
    for i, model in enumerate(MODELS):
        for j, (head, name) in enumerate(CURVE_HEADS):
            ax = axes[i][j]
            g = c[(c["model"] == model) & (c["head"] == head)]
            for (k, split), gg in g.groupby(["copy", "split"]):
                ax.plot(gg["epoch"], gg["loss"], color=SPLIT_COLORS[split], lw=0.8, alpha=0.7, zorder=2)
            ax.axhline(1.0, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=3)
            ax.set_ylim(0, 1.6)
            ax.set_title(name if i == 0 else "", fontsize=8.5, color=INK, loc="left")
            ax.tick_params(labelsize=6.5, colors=MUTED)
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#bbbbbb")
            if i == 1:
                ax.set_xlabel("epoch", fontsize=7, color=MUTED)
        axes[i][0].set_ylabel(f"{MODELS[model]}\nloss ÷ baseline", fontsize=7.5, color=INK)
    axes[0][0].text(axes[0][0].get_xlim()[1] * 0.97, 1.03, "baseline", fontsize=6.3, color=MUTED, ha="right",
                    va="bottom")
    handles = [Line2D([], [], color=v, lw=1.4, label=k) for k, v in SPLIT_COLORS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=0.6)
    fig.savefig(OUT / "operator_curves.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    c = curve_rows()
    c.to_csv(OUT / "operator_curves.csv", index=False)
    curves_figure(pd.read_csv(OUT / "operator_curves.csv"))
    print("wrote operator_curves.csv and operator_curves.png in", OUT)


if __name__ == "__main__":
    main()
