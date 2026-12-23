"""Training and validation loss per epoch, from the curve re-runs in artifacts/_curves.

    python scripts/training_curves.py

The frozen copies did not keep their per-epoch history, so these curves come from re-running the same
training (same settings, data and seeds) with the train split scored every epoch (--curves). The
re-runs end at slightly different epochs from the frozen copies (training is not bit-for-bit
repeatable); their shapes are what the figure shows. Final scores of the frozen copies themselves:
scripts/model_card_metrics.py.

Writes artifacts/model_card/training_curves.csv (model, stage, copy, epoch, split, loss) and
training_curves.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "artifacts" / "_curves"
OUT = ROOT / "artifacts" / "model_card"
RUNS = {"hgwm": CURVES / "outlook_6g_pretrain" / "mlp" / "snapshot_full",
        "features_only": CURVES / "operators_6f_v31" / "mlp" / "features-only"}
COLORS = {"train": "#257de0", "validation": "#f47230"}      # categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def rows_of(model: str, folder: Path) -> list[dict]:
    rows = []
    for member in sorted(folder.glob("member_*")):
        k = int(member.name.split("_")[1])
        h = json.loads((member / "history.json").read_text(encoding="utf-8"))
        stages = {"fine-tune": h["finetune"], "pre-train": h["pretrain"]} if isinstance(h, dict) else {"train": h}
        for stage, seq in stages.items():
            for r in seq:
                if stage == "pre-train":
                    pairs = {"train": r["train"], "validation": r["validation"]}
                else:
                    pairs = {"train": r.get("train_total"), "validation": r.get("val_total")}
                for split, loss in pairs.items():
                    if loss is not None:
                        rows.append({"model": model, "stage": stage, "copy": k, "epoch": r["epoch"],
                                     "split": split, "loss": loss})
    return rows


def panel(ax, df: pd.DataFrame, title: str, log: bool) -> None:
    for (split, _), g in df.groupby(["split", "copy"]):
        ax.plot(g["epoch"], g["loss"], color=COLORS[split], lw=1.2, alpha=0.75)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("epoch", fontsize=8, color=MUTED)
    ax.set_ylabel("loss", fontsize=8, color=MUTED)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(ticker.LogLocator(subs=(2, 5)))
    ax.grid(True, color=GRID, lw=0.6)
    ax.tick_params(which="both", labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def main() -> int:
    df = pd.DataFrame([r for m, f in RUNS.items() for r in rows_of(m, f)])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "training_curves.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    panel(axes[0], df[(df.model == "hgwm") & (df.stage == "pre-train")],
          "HGWM encoder pre-training\n(next-week state)", log=False)
    panel(axes[1], df[(df.model == "hgwm") & (df.stage == "fine-tune")],
          "HGWM fine-tuning\n(all operators + outlook)", log=True)
    panel(axes[2], df[df.model == "features_only"], "Features-only\n(all operators)", log=True)
    handles = [plt.Line2D([], [], color=c, lw=2, label=s) for s, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "training_curves.png", dpi=200)
    print(df.groupby(["model", "stage", "split"])["epoch"].max().to_string())
    print(f"Wrote {OUT / 'training_curves.csv'} and training_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
