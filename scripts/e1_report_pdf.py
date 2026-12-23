"""E1 report for the mentor team as a PDF: set-up, model changes, training scores, E1 results, the
cost question and where every file is.

    python scripts/e1_report_pdf.py

Every table is read from a CSV or JSON in artifacts/ (named under each table); the text around the
tables is written here. Run after scripts/model_card_metrics.py and scripts/training_curves.py.
Writes docs/E1_report.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts"
OUT = ROOT / "docs" / "E1_report.pdf"
SHARED, SEPARATE = A / "e1_closed_loop_shared_draws", A / "e1_closed_loop"
HGWM_DIR = "artifacts/outlook_6g_pretrain_late_only/mlp/snapshot_full"
FO_DIR = "artifacts/operators_6f_v31_late_only/mlp/features-only"
FREEZE_COMMIT = "99958dc"  # Vizuara repository commit holding the frozen code and weights
REPO_URL = "github.com/sudhindraramakrishnas/HGWM-Hybrid-Graph-World-Model-"
WEEKS = (1, 4, 8, 13)
QTY = {"on_hand": "Stock", "in_transit": "In transit", "receipts": "Receipts", "started": "Production started",
       "backlog": "Backlog"}
MODELS = {"hgwm": "HGWM", "features_only": "Features-only", "fixed_rule": "Fixed rule",
          "best_possible_estimated": "Floor"}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9, leading=12, alignment=TA_LEFT, spaceAfter=4)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.5, leading=9, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=10, bulletIndent=0)
SUBBULLET = ParagraphStyle("subbullet", parent=BODY, leftIndent=22, bulletIndent=12, spaceAfter=2)


def p(text: str, style=BODY) -> Paragraph:
    return Paragraph(text, style)


def bullets(items: list[str]) -> list:
    return [Paragraph(t, BULLET, bulletText="-") for t in items]


def table(rows: list[list], widths: list[float] | None = None, source: str | None = None) -> list:
    data = [[c if isinstance(c, Paragraph) else Paragraph(str(c), CELLB if i == 0 else CELL) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths] if widths else None, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3fa")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    out = [t]
    if source:
        out.append(p(f"Source: {source}", SMALL))
    out.append(Spacer(1, 4))
    return out


def f1(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def f3(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


# ---------- data ----------

def cl_table(folder: Path) -> pd.DataFrame:
    return pd.read_csv(folder / "closed_loop_table.csv")


def bias(folder: Path) -> pd.DataFrame:
    """Mean bias % (mean path - truth) per run, model, quantity and week."""
    d = pd.read_parquet(folder / "closed_loop_rows.parquet")
    d = d[d.h.isin(WEEKS)]
    g = d.assign(diff=d["mean"] - d["truth"], abs_truth=d["truth"].abs()).groupby(["run", "model", "quantity", "h"])
    return (100 * g["diff"].sum() / g["abs_truth"].sum()).rename("bias").reset_index()


def coverage(folder: Path) -> pd.DataFrame:
    d = pd.read_parquet(folder / "closed_loop_rows.parquet")
    d = d[d.h.isin(WEEKS) & (d.run == "closed_loop")]
    d = d.assign(inside=(d.truth >= d.p10) & (d.truth <= d.p90))
    return d.groupby(["model", "h"])["inside"].mean().rename("coverage").reset_index()


def val(t: pd.DataFrame, model: str, qty: str, h: int, col: str):
    r = t[(t.model == model) & (t.quantity == qty) & (t.h == h)]
    return float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else float("nan")


# ---------- sections ----------

def front() -> list:
    s = [p("E1: closed-loop check of the logged policy (P00)", ss["Title"]),
         p("HGWM bootcamp project, ranking unseen planning policies with a world model. Draft, 22 December 2026.", SMALL),
         p("Model versions in every table: HGWM <b>a067df8ab97e</b>, features-only <b>998253cc00b5</b> (content hashes "
           "of the five copies and their extra files, from each run's run_manifest.json). Frozen in git commit "
           f"<b>{FREEZE_COMMIT}</b> ({REPO_URL}), with the code and the weights.", SMALL),
         p("Summary", H1)]
    s += bullets([
        "<b>Main observations</b> are in section 4.5, after the result tables.",
        "The P00 test passes: given the logged states the planner reproduces every logged production plan, safety-stock "
        "boost and expedite; the order mismatches all trace to actual parts use differing from plan.",
        "No true delivery date reaches the models (end-to-end leak test).",
        "Open: one question on the cost J (section 6), three proposed settings to confirm, and the 40-policy run, which "
        "is the same run E2 needs (section 7)."])
    return s


def highlight(flowables: list, color: str = "#f47230", fill: str = "#fff6f0") -> Table:
    """A tinted box around key content (the frozen models, the data)."""
    t = Table([[flowables]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, colors.HexColor(color)),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(fill)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def network() -> list:
    mc = A / "model_card"
    s = [p("1. Architecture, code, data and training", H1), p("1.1 Neural-network architecture", H2),
         p("<b>In one sentence:</b> HGWM sees the plant as a network of linked parts, lets each part learn from "
           "the parts it is linked to, and then predicts, item by item, what happens next week under a policy's "
           "decisions.", BODY),
         KeepTogether([Image(str(mc / "overview.png"), width=170 * mm, height=74.4 * mm),
                       p("Figure 1. The network in five steps. Source: artifacts/model_card/overview.png "
                         "(scripts/overview_diagram.py).", SMALL)]),
         p("<b>The words used below</b>", BODY)]
    s += bullets([
        "<b>Part (node):</b> one of 59 things in the plant: 33 items (pumps, components, bought parts), 4 "
        "production lines, 12 suppliers and 10 demand streams. <b>Link (edge):</b> a real relation between two "
        "parts, such as 'item A uses item B' (BOM) or 'supplier S1 supplies steel bar G'.",
        "<b>16 numbers:</b> the network's own short description of a part. It starts from that part's data for "
        "the week (stock, orders, recent deliveries, and so on) and is refined in steps 3 and 4.",
        "<b>Learned tag (node ID):</b> 16 numbers per part, learned in training and the same every week. It lets "
        "the network tell apart two parts whose data look alike. A check found no clear link between the "
        "suppliers' tags and their delay rates (artifacts/node_id_probe).",
        "<b>Learning from links (message passing):</b> each part collects the 16 numbers of the parts it is linked "
        "to and uses them to update its own. After a few rounds, each part's numbers reflect its neighbourhood, "
        "e.g. a pump 'knows' its components are short. This is the graph neural network (GNN).",
        "<b>Small networks (MLPs):</b> four predictors, one per kind of event, each run for every item.",
        "<b>Features-only model:</b> the comparison model. It has the same four small networks, but fed with "
        "hand-made features instead of steps 1-4.",
    ])
    s += [p("<b>Detail, for readers who want the shapes and weights.</b> Figure 2 follows one week through the "
            "network, one lane per kind of part, with the size of every list of numbers and the weights of every "
            "block. Two steps are left out of Figure 1 for simplicity: after step 4, the suppliers also compare "
            "notes with all 12 suppliers (one attention layer), and each item is joined with its line's or "
            "supplier's 16 numbers before the four small networks. Figure 3 shows one round of message passing "
            "and how the weights add up: stage 1 = 2,592 (input layers) + 944 (tags) + 3 x 9,408 (rounds) = "
            "31,760.", BODY),
         KeepTogether([Image(str(mc / "network.png"), width=150 * mm, height=195 * mm),
                       p("Figure 2. HGWM, one frozen copy (member_0): the shape after every step and the weights "
                         "of every block. Source: artifacts/model_card/network.png (scripts/network_diagram.py).",
                         SMALL)]),
         KeepTogether([Image(str(mc / "mp_layer.png"), width=170 * mm, height=114.75 * mm),
                       p("Figure 3. Inside one message-passing layer, for one item node. An item receives along 5 of "
                         "the 8 relation types; a line, supplier or demand node receives along 1. Source: "
                         "artifacts/model_card/mp_layer.png (scripts/mp_layer_diagram.py). Code: "
                         "src/hgwm/encoder/world.py (MultiAggLayer, stages 1-2), src/hgwm/encoder/outlook_heads.py "
                         "(supplier attention), src/hgwm/operators/heads.py and model.py (readout and heads).",
                         SMALL)])]
    w = pd.read_csv(mc / "network_weights.csv").fillna("")
    rows = [["Block", "Part", "Formula", "Weights", "In rollouts"]]
    for r in w.itertuples():
        used = "-" if r.part.startswith("total") or r.block == "one message-passing layer" else (
            "no" if r.block == "training only" else "yes")
        bold = r.part.startswith("total")
        cells = [r.block, r.part, r.formula.replace("x", " x "), f"{r.weights:,}", used]
        rows.append([p(f"<b>{c}</b>" if bold else str(c), CELL) for c in cells])
    s.append(p("Weights of one HGWM copy, part by part (16 x 16 means a 16-in, 16-out weight matrix; "
               "+16 is its bias).", BODY))
    s += table(rows, [36, 50, 52, 17, 17], "artifacts/model_card/network_weights.csv")
    return s


def code() -> list:
    s = [p("1.2 Code: key folders", H2),
         p(f"All code, the frozen weights and the result files are in the git repository (commit {FREEZE_COMMIT}); "
           "paths below are relative to it. Python package <b>src/hgwm</b>:", BODY)]
    s += table([
        ["Folder", "What it does", "Key files"],
        ["src/hgwm/datagen", "The synthetic generator: the true system. Demand, suppliers, lines, the planner "
                             "(P00 rules), S&amp;OP, customers. Also runs any policy from a saved start state.",
         "generate.py, planning.py, policy_rules.py, policy_run.py, fixed_run.py"],
        ["src/hgwm/data", "Loads the generator's CSV tables, splits weeks, builds decisions and labels.",
         "loader.py, splits.py, decisions.py, labels.py"],
        ["src/hgwm/graph", "The plant graph: node and edge types, weekly node features.",
         "schema.py, build_graph.py, features.py"],
        ["src/hgwm/encoder", "Stage 1-2 network, input scaling, pre-training, the outlook heads.",
         "world.py, gnn.py, normalize.py, pretrain.py, outlook_heads.py"],
        ["src/hgwm/operators", "Stage 3 heads, their training rows and losses, the delay refit, lateness.",
         "heads.py, model.py, train.py, evaluate.py, delay_refit.py, lateness.py"],
        ["src/hgwm/transition", "One rollout week: the fixed bookkeeping (BOM, stock, WIP, receipts, backlog) "
                                "around the learned operators; start states, open orders, noise.",
         "step.py, week_operators.py, bookkeeping.py, backlog.py, open_order_odds.py, lateness_start.py, residuals.py"],
        ["src/hgwm/policy", "Closed-loop evaluation: the planner on predicted paths, cost J, the E1 check, floors.",
         "planner.py, closed_loop.py, closed_loop_check.py, cost.py, luck_floor.py, truth_swap.py"],
        ["src/hgwm/kpi, scenarios, diagnostics, ui", "Supporting: KPIs, what-if scenarios, checks on hidden "
                                                     "values, the network viewer.", "-"],
        ["scripts/", "Command-line entry points: data generation, training, E1, E2, reports.",
         "gen_synthetic.py, outlook_6g.py, world_encoder.py, e1_closed_loop_check.py, e2_rank_policies.py"],
        ["config/", "All settings.", "data_gen_large.yaml, model.yaml, splits.yaml, policy_eval*.yaml"],
        ["tests/", "One folder per package; 134 tests in the suites used here, all passing.", "-"],
        ["artifacts/", "Trained models and every result CSV (not code).", "see section 8"],
    ], [34, 82, 58])
    return s


def data_and_models() -> list:
    s = [p("1.3 Data and frozen models", H2)]
    inner = [p("<b>Data</b>: data_large/seed_0 ... seed_7 (57 MB), one folder per dataset, made by scripts/"
               "gen_synthetic.py with config/data_gen_large.yaml (generator 3.1.0). Each holds 260 weeks after a "
               "26-week burn-in, as CSV tables: master data (mdm_*: parts, BOM, lines, suppliers), transactions "
               "(tx_*: demand, orders, receipts, production, stock, backlog, S&amp;OP) and the graph (gnn_*).", CELL),
             Spacer(1, 3),
             table([["Split", "Datasets", "Weeks", "Used for"],
                    ["Train", "seed_0, seed_1, seed_2", "2-182", "fitting every weight"],
                    ["Validation", "seed_0, seed_1, seed_2", "183-221", "early stopping, noise bands, choosing settings"],
                    ["Scored", "seed_3 ... seed_7", "up to 221", "E1 (and E2): never trained on or tuned on"],
                    ["Untouched", "all", "222-260", "kept for the final test"]], [24, 42, 22, 76])[0]]
    s += [highlight(inner), Spacer(1, 6)]
    inner = [p("<b>Frozen models: 5 copies each</b> (copies differ only by random seed: initial weights, dropout, "
               "batch order; same data)", CELL), Spacer(1, 3),
             table([["Model", "Folder", "Version"],
                    ["HGWM", HGWM_DIR + "/member_0 ... member_4", "a067df8ab97e"],
                    ["Features-only", FO_DIR + "/member_0 ... member_4", "998253cc00b5"],
                    ["Fixed rule", "code only (src/hgwm/transition/week_operators.py), 1 path", "fixed"]], [24, 112, 28])[0],
             Spacer(1, 3),
             table([["File next to the copies", "Content"],
                    ["member_k/model.pt, model.json", "weights and settings of copy k (best epochs, delay refit)"],
                    ["residuals.json", "residual pools for the noise bands (HGWM)"],
                    ["open_order_odds.parquet", "delay odds for every purchase order, per copy (orders open at a start)"],
                    ["lateness.json", "late in-house lots and linked supplier delays"],
                    ["../../scaler_world.json, condition_scaler.json", "input scalers, fitted on the training weeks"]],
                   [64, 100])[0]]
    s += [highlight(inner, "#257de0", "#f2f7fd"), Spacer(1, 4),
          p(f"In the git repository at commit {FREEZE_COMMIT}: code, weights and the files next to the copies. "
            "The datasets are not; scripts/gen_synthetic.py re-makes them (same seed, same data).", SMALL)]
    return s


def methodology() -> list:
    s = [p("1.4 Training methodology", H2),
         p("Every fit uses seeds 0-2 only: weights on weeks 2-182, early stopping and calibration on weeks 183-221 (the "
           "linked-delay fit uses weeks 2-221). "
           "Optimiser AdamW (learning rate 0.003, weight decay 0.001), 64 weekly graphs per batch, gradient clip 5, "
           "the best validation epoch kept. Each copy k uses random seed k.", BODY)]
    s += table([
        ["Step", "What is trained", "Loss and stopping", "Script / output"],
        ["1", "Data: 8 datasets from the generator", "-", "scripts/gen_synthetic.py -> data_large/"],
        ["2", "HGWM encoder pre-training (stage 1)", "Mean squared error on next week's scaled state (60 columns) "
              "+ 0.3 x auxiliary heads; max 150 epochs, stop after 20 without improvement",
         "scripts/outlook_6g.py --pretrain"],
        ["3", "HGWM fine-tuning: stages 1-3 together + outlook heads", "Sum of head losses, each relative to its "
              "baseline (weighted L1 for allocation, production, yield, fill; cross-entropy for delay) + outlook "
              "loss; encoder at learning rate / 10; max 300 epochs, patience 50",
         "scripts/outlook_6g.py --finetune full -> outlook_6g_pretrain/"],
        ["4", "Features-only heads", "Same head losses; max 200 epochs, patience 25",
         "scripts/world_encoder.py -> operators_6f_v31/"],
        ["5", "Supplier-delay head retrained (both models)", "Cross-entropy with early = on time, every order "
              "once; only this head moves; stops at its own best validation epoch",
         "scripts/refit_delay.py -> *_late_only/"],
        ["6", "Noise bands (HGWM)", "Residuals (actual - predicted) on validation weeks, binned by prediction",
         "scripts/fit_residuals.py -> residuals.json"],
        ["7", "Odds for orders open at a start", "The delay head run on each order's placement week",
         "scripts/open_order_odds.py"],
        ["8", "Late in-house lots, linked supplier delays", "Logistic regression on line load (5 bootstrap "
              "copies); pairwise likelihood for the linked delays", "scripts/fit_lateness.py -> lateness.json"],
    ], [10, 42, 72, 50], "config/model.yaml, src/hgwm/operators/train.py, src/hgwm/encoder/pretrain.py")
    s.append(p("Scores of the frozen copies on each split are in section 3.", SMALL))
    return s


def setup() -> list:
    s = [p("1.5 E1 set-up", H2)]
    s += table([
        ["Item", "Setting"],
        ["Start weeks", "30: six per dataset on seeds 3-7, weeks 31 to 208 (first 31, shift 7 per dataset, step 29), "
                        "so every run ends by week 221."],
        ["Horizon", "13 weeks; scores shown at weeks 1, 4, 8 and 13."],
        ["Policy", "P00 = the generator's own planning rules (the logged policy). Each week it decides orders, "
                   "production plans, safety-stock boosts and expedites on the state it is given. Monthly S&amp;OP "
                   "decisions are copied from the logged run (the same for every policy)."],
        ["Demand", "The recorded demand on both sides (E1 to E4), so any gap is the model's own error."],
        ["Paths", "5 copies x 4 paths = 20 paths per learned model. Same draws: the 4 random streams are reused in "
                  "every copy. The fixed rule has one path (no randomness)."],
        ["Truth", "The generator running P00 from the same start state."],
        ["Error %", "100 x sum |median path - truth| / sum |truth|, over the 23 parts and 30 starts."],
        ["Bias %", "100 x sum (mean path - truth) / sum |truth|; negative = too low."],
        ["Floor", "The generator itself from the same start with fresh luck after the start week, estimating supplier "
                  "reliability from goods receipts as the models must (20 paths). A model cannot be expected to beat it."],
    ], [28, 146], "config/policy_eval.yaml, config/policy_eval_shared_draws.yaml")
    s.append(KeepTogether([p("Runs compared:", BODY)] + bullets([
        "<b>Closed loop</b>: P00 decides every week on the model's predicted state. This is the E1 check.",
        "<b>Replay</b>: the logged decisions are fed in. Shortfalls that never happened in history default to "
        "'wait', which inflates backlog at weeks 8 and 13.",
        "<b>P00's decisions given</b> (replay_p00): the generator's own P00 decisions are fed to the model, which "
        "isolates the model's training gap from the policy's reactions.",
        "<b>Section 13.2</b>: the white paper's back-test, an 8-week replay of the logged decisions on other start "
        "weeks, with the older operators and noise off (scored at weeks 1, 4 and 8)."])))
    return s


def changes() -> list:
    s = [p("2. Changes to the operators and the rollout since section 13.2", H1),
         p("Each change was found by the closed-loop check or the backlog diagnosis on the training datasets "
           "(seeds 0-2) and only then scored on seeds 3-7. Nothing was tuned on seeds 3-7.", BODY)]
    s += table([
        ["#", "Change", "Before", "Now", "Why / evidence"],
        ["1", "Supplier-delay operator retrained (21 Dec)",
         "Early deliveries were a class to predict; late orders weighted up; stopped at the best epoch of all heads.",
         "Early counted as on time; every order counts once; stops at the delay head's own best validation epoch. "
         "Encoder and other heads unchanged.",
         "Early is not an error (your guidance). Held-out log loss 0.474 to 0.467; predicted late share 20.8% "
         "to 12.8% (actual 15.2%). Table 3.3."],
        ["2", "Orders open at the start get the delay operator",
         "Only orders placed during the 13 weeks got a delay from the operator; orders already open arrived on "
         "their promised week (features-only) or took a past outcome (HGWM).",
         "The operator is run on every open order on the state of its placement week, as in training; only arrival "
         "weeks after the start are kept and re-weighted.",
         "Open orders use the same operator as new orders, on what was known at their placement."],
        ["3", "Expedites placed before the start",
         "An open order expedited before the start still arrived on its original promised week.",
         "Its expected week moves earlier by the weeks gained. Only the fact that it was expedited is read, "
         "never the arrival columns.",
         "HGWM closed-loop week-1 error: stock 18.5 to 11.7, receipts 34.9 to 19.8."],
        ["4", "Late in-house lots (new, learned)",
         "Nothing predicted an in-house lot finishing after its planned week.",
         "Logistic model on how loaded the line is (now and a decaying memory); a late lot finishes one week "
         "later. 5 bootstrap copies, one per model copy.",
         "Backlog diagnosis: the largest missing cause. Validation: 10.8% predicted vs 10.9% actual, AUC 0.908."],
        ["5", "Linked supplier delays (new, learned)",
         "Each order's delay drawn independently.",
         "Delays of one supplier move together through a shared weekly factor (Gaussian copula, AR(1)); each order "
         "keeps the delay head's odds. The start factor is drawn from deliveries seen up to the start only.",
         "Backlog diagnosis: late deliveries come in clusters. rho 0.55, phi 0.71 (HGWM)."],
        ["6", "Customer behaviour after a shortage",
         "Not the same rule on both sides.",
         "The generator's own rule (wait, lump or cancel) with each path's own shortage memory and the same draws.",
         "Same rule on both sides (E1 prep)."],
        ["7", "Planner on predicted paths",
         "-",
         "The generator's planner runs on each predicted path and feeds the model its own plan; the supplier's "
         "usual order size is recorded so a fixed-decision run reproduces P00 exactly.",
         "Needed for closed loop and for the fixed-decision floor."],
    ], [6, 26, 40, 50, 48], "artifacts/delay_refit/scores.csv, artifacts/lateness/fit.csv, artifacts/backlog_diagnosis/")
    fx = pd.read_csv(A / "backlog_diagnosis" / "fixes.csv")
    fx = fx[(fx["mode"] == "closed") & (fx["weeks"] == "1-13") & (fx["step"] == "backlog")]
    names = {"none": "As before (no fix)", "late_lots": "+ late in-house lots", "linked": "+ linked supplier delays",
             "lots_linked": "+ both (used)"}
    rows = [["HGWM on seeds 0-2, 30 starts, closed loop", "Backlog bias % weeks 1-13", "95% interval"]]
    for k, label in names.items():
        r = fx[fx["swapped"] == k]
        if len(r):
            r = r.iloc[0]
            rows.append([label, f1(r.bias_pct), f"{r.low:.1f} to {r.high:.1f}"])
    s.append(KeepTogether([p("Effect of changes 4 and 5 in the backlog diagnosis (training datasets):", BODY)]
                          + table(rows, [80, 45, 45], "artifacts/backlog_diagnosis/fixes.csv (scripts/backlog_diagnosis_report.py)")))
    s.append(p("<b>Leak check.</b> tests/operators/test_no_future_deliveries.py scrambles every receipt, expedite "
               "arrival column, supplier-performance record and pipeline row after week 150 and checks that every "
               "model input up to week 150 is unchanged. It passes. Hidden supplier reliability is zeroed by the "
               "input scaler. All test suites pass (transition 58, operators 39, policy 26, scenarios 11).", BODY))
    return s


def fig(name: str, height_mm: float, source: str) -> KeepTogether:
    """A chart from artifacts/model_card at full text width, with its source line."""
    return KeepTogether([Image(str(A / "model_card" / name), width=170 * mm, height=height_mm * mm),
                         p("Source: " + source, SMALL), Spacer(1, 4)])


def training() -> list:
    s = [p("3. Training: loss and accuracy", H1)]
    # 4.1 encoder
    s.append(p("3.1 HGWM encoder", H2))
    hg = [json.loads((ROOT / HGWM_DIR / f"member_{k}" / "model.json").read_text()) for k in range(5)]
    pre_val = [0.4662, 0.4514, 0.4182, 0.4241, 0.4847]   # from the training logs, see the note below
    pre_ep = [48, 54, 94, 58, 49]
    rows = [["Copy", "Pre-training best epoch", "Pre-training validation loss", "Fine-tune best epoch",
             "Delay refit best epoch"]]
    for k in range(5):
        rows.append([k, pre_ep[k], f3(pre_val[k]), hg[k]["best_epoch"], hg[k]["delay_refit"]["best_epoch"]])
    s += table(rows, [14, 38, 42, 38, 38], "artifacts/outlook_6g_pretrain_full.log (copies 0-2), "
               "artifacts/outlook_6g_pretrain/report_6g_full_5copies.json (copies 3-4), member_k/model.json")
    s.append(p("Pre-training loss = mean squared error of next week's scaled state (60 state columns, averaged per node type, plus the auxiliary loss). The frozen "
               "copies did not keep per-epoch training loss; the curves in 3.4 come from re-running the same "
               "training.", SMALL))
    rep = json.loads((A / "outlook_6g_pretrain" / "report_6g_full_5copies.json").read_text())
    labels = {"dem_4w": "Demand, next 4 weeks", "disp_cancel": "Backlog cancelled", "bl_cleared": "Backlog cleared",
              "lot_late": "In-house lot late", "attain": "Plan attainment", "line_attain": "Line attainment",
              "sop_expedite": "S&amp;OP expedite", "late_share": "Supplier late share", "delay": "Supplier delay",
              "short_share": "Supplier short share"}
    rows = [["Outlook head (encoder output)", "Rows", "Loss vs history rule (1.0 = rule)", "Loss vs constant",
             "80% band coverage"]]
    for c, label in labels.items():
        o = rep["outlook"][c]
        rows.append([label, o["snapshot"]["n"], f3(o["snapshot"]["loss"] / o["rule"]["loss"]),
                     f3(o["constant"]["loss"] / o["rule"]["loss"]),
                     "-" if o["snapshot"].get("coverage_80") is None else f"{o['snapshot']['coverage_80']:.2f}"])
    s.append(p("What the encoder learned, scored on the held-out datasets (5-copy average; lower is better):", BODY))
    s += table(rows, [52, 18, 40, 32, 28], "artifacts/outlook_6g_pretrain/report_6g_full_5copies.json (scripts/outlook_6g.py)")

    # 4.2 operators
    s.append(CondPageBreak(135 * mm))
    s += [
        p("3.2 Operator heads: loss per epoch", H2),
        p("Each head's loss during fine-tuning, one line per copy, train in blue and validation in orange, like "
          "3.4. The loss is divided by the baseline's loss on the train rows, so 1.0 (dashed line) = no better than "
          "the baseline. For allocation, production, yield and fill the loss is the absolute error in units, so "
          "these curves are also the accuracy over training; for supplier delay it is the log loss. Early stopping "
          "keeps the epoch with the lowest total validation loss.", BODY),
        fig("operator_curves.png", 92.1, "artifacts/model_card/operator_curves.csv, from the curve re-runs in "
            "artifacts/_curves (as in 3.4); chart: scripts/operator_metrics_plots.py")]
    s.append(p("What the curves show:", BODY))
    s += bullets([
        "<b>Allocation and production</b> keep improving on validation data through training.",
        "<b>Yield</b> levels off early, a little below the baseline.",
        "<b>Fill</b> sits on its baseline on train data from the first epochs: the head learns little more than "
        "'delivers in full'.",
        "<b>Supplier delay</b> stops improving on validation data after 40-100 epochs while train loss keeps "
        "falling: over-fitting, which the delay retraining (3.3) addresses.",
        "Validation can sit below train because both splits are divided by the same train-rows baseline, not by "
        "each split's own baseline."])
    m = pd.read_csv(A / "model_card" / "operator_metrics.csv")
    copies = m[m["copy"] != "average"]
    rows = [["Model", "Split", "Allocation", "Production", "Yield", "Fill"]]
    for model in ("hgwm", "features_only"):
        for split in ("train", "validation", "held_out"):
            g = copies[(copies.model == model) & (copies.split == split)]
            rows.append([MODELS[model], split.replace("_", "-")] +
                        [f"{g[c].mean():.3f} ± {g[c].std():.3f}" for c in
                         ("loss_allocation", "loss_production", "loss_yield", "loss_fill")])
    s.append(KeepTogether([p("Loss of the frozen copies by split, including the held-out datasets that the curves "
                             "do not cover (relative to the baseline, 1.0 = baseline; mean ± standard deviation over "
                             "the 5 copies). Train = seeds 0-2 weeks 2-182; validation = seeds 0-2 weeks 183-221; "
                             "held-out = seeds 3-7.", BODY)]
                          + table(rows, [26, 22, 30, 30, 30, 30],
                                  "artifacts/model_card/operator_metrics.csv (scripts/model_card_metrics.py)")))

    avg = m[m["copy"] == "average"]
    rows = [["Model", "Split", "Allocation MAE (base)", "Production MAE (base)", "Yield MAE (base)",
             "Fill MAE (base)", "Delay log loss", "Late AUC", "Late share pred / actual"]]
    for model in ("hgwm", "features_only"):
        for split in ("train", "validation", "held_out"):
            r = avg[(avg.model == model) & (avg.split == split)].iloc[0]
            rows.append([MODELS[model], split.replace("_", "-"),
                         f"{r.allocation_mae_units:.2f} ({r.allocation_baseline_mae_units:.2f})",
                         f"{r.production_mae_units:.2f} ({r.production_baseline_mae_units:.2f})",
                         f"{r.yield_mae_units:.2f} ({r.yield_baseline_mae_units:.2f})",
                         f"{r.fill_mae_units:.1f} ({r.fill_baseline_mae_units:.1f})",
                         f3(r.delay_log_loss), f3(r.delay_auc_late),
                         f"{100 * r.delay_late_predicted:.1f}% / {100 * r.delay_late_actual:.1f}%"])
    s.append(KeepTogether([p("3.3 Operator heads: accuracy by split", H2),
                           p("5-copy average. MAE = mean absolute error in units per row; in brackets the simple "
                             "baseline (allocation: proportional share; production: average start ratio; yield: "
                             "average yield per part; fill: full shipment). Delay scored with early = on time.", BODY)]
                          + table(rows, [20, 16, 22, 22, 20, 20, 16, 14, 22], "artifacts/model_card/operator_metrics.csv")))
    s.append(p("Reading:", BODY))
    s += bullets([
        "<b>Allocation and production</b> beat their baselines clearly on held-out data.",
        "<b>Yield and fill</b> are at their baselines in units (held-out yield 1.37 vs 1.35, fill 38.6 vs 38.6), so "
        "those heads add little; the fill head's loss is 22% above its baseline on held-out data.",
        "<b>Validation weeks</b> are harder for every model and for the baselines too, so for the four quantity heads "
        "the gap from train to validation is the period, not over-fitting.",
        "<b>Supplier delay:</b> the retrained head ranks well (AUC 0.73 held-out) but predicts 12.8% late against "
        "15.2% actual on held-out data, and 23.3% against 20.9% on validation weeks."])
    rf = pd.read_csv(A / "delay_refit" / "scores.csv")
    rf = rf[rf["copy"] == "average"]
    rows = [["Model", "Split", "Version", "Log loss", "Late AUC", "Late share predicted", "Late share actual"]]
    for _, r in rf.iterrows():
        rows.append([MODELS[r.model], r.split, "before" if r.version == "old" else "retrained", f3(r.log_loss),
                     f3(r.auc_late), f"{100 * r.late_predicted:.1f}%", f"{100 * r.late_actual:.1f}%"])
    s.append(KeepTogether([p("Supplier-delay head before and after the retraining (change 1), both scored with "
                             "early = on time:", BODY)]
                          + table(rows, [24, 20, 20, 20, 20, 33, 33], "artifacts/delay_refit/scores.csv (scripts/refit_delay.py)")))
    lt = pd.read_csv(A / "lateness" / "fit.csv")
    rows = [["Model", "Linked delays rho", "phi", "Late lots: validation actual", "predicted", "log loss (constant)",
             "AUC"]]
    for _, r in lt.iterrows():
        rows.append([MODELS[r.model], f3(r.rho), f3(r.phi), f"{100 * r.late_val:.1f}%",
                     f"{100 * r.predicted_val:.1f}%", f"{r.log_loss_val:.3f} ({r.log_loss_val_constant:.3f})",
                     f3(r.auc_val)])
    s.append(KeepTogether([p("Late in-house lots and linked supplier delays (changes 4 and 5), fitted on seeds 0-2:", BODY)]
                          + table(rows, [26, 26, 16, 34, 20, 30, 18], "artifacts/lateness/fit.csv (scripts/fit_lateness.py)")))
    s.append(KeepTogether([p("3.4 Training curves", H2), Image(str(A / "model_card" / "training_curves.png"), width=170 * mm, height=51 * mm), p("Loss per epoch, one line per copy. Re-runs of the same training (same settings, data and seeds) with "
               "the train split scored every epoch; their stopping epochs differ slightly from the frozen copies. "
               "Early stopping keeps the best validation epoch: pre-training validation flattens near epoch 20 while "
               "training loss keeps falling. Fine-tuning losses are sums over heads (raw units), on a log scale. "
               "Source: artifacts/model_card/training_curves.csv (scripts/training_curves.py).", SMALL)]))
    return s


def results() -> list:
    s = [p("4. E1 results", H1)]
    t, b, cov = cl_table(SHARED), bias(SHARED), coverage(SHARED)
    s.append(p("4.1 HGWM: closed loop next to section 13.2 (error %, weeks 1 / 4 / 8 / 13, same draws)", H2))
    rows = [["Quantity", "Section 13.2", "Replay", "P00's decisions given", "Closed loop", "Floor"]]

    def series(model, col):
        return " / ".join(f1(val(t, model, q_, h, col)) for h in WEEKS)
    for q, label in QTY.items():
        q_ = q
        rows.append([label, series("hgwm", "section_13_2"), series("hgwm", "replay"), series("hgwm", "replay_p00"),
                     f"<b>{series('hgwm', 'closed_loop')}</b>", series("best_possible_estimated", "closed_loop")])
    s += table(rows, [24, 29, 29, 30, 32, 30], "artifacts/e1_closed_loop_shared_draws/closed_loop_table.csv "
               "(scripts/e1_closed_loop_check.py)")
    s.append(p("Section 13.2 was scored to week 8 only. The floor's week-1 backlog error is high because what "
               "customers do with a shortage is redrawn.", SMALL))
    s.append(KeepTogether([p("What the columns mean. Section 13.2, Replay and P00's decisions given are open loop: "
                             "the decisions are fixed in advance and do not react to the model's predictions.", BODY)]
                          + table([
        ["Column", "Who decides", "Truth (scored against)", "Set-up"],
        ["Section 13.2", "The logged decisions, fed in (open loop)", "The logged history",
         "White-paper back-test: 46 starts per dataset, 8 weeks, 3 copies, the older operators (before section 2's "
         "changes), noise off"],
        ["Replay", "The logged decisions, fed in (open loop)", "The logged history",
         "E1 set-up: 30 starts, 13 weeks, 5 copies x 4 paths, the frozen model"],
        ["P00's decisions given", "P00's decisions made in the generator on the true state from the same start, "
         "fed in (open loop)", "The generator's P00 run", "E1 set-up"],
        ["Closed loop", "P00 decides each week on the model's predicted state", "The generator's P00 run",
         "E1 set-up"],
        ["Floor", "The generator itself, with fresh luck after the start", "The generator's P00 run",
         "The error no model can be expected to beat"],
    ], [28, 50, 34, 62])))
    s.append(KeepTogether([p("What the rows mean. They are not the heads: they are plant quantities from the full "
                             "13-week run. Each week the heads predict, and the fixed plant bookkeeping turns those "
                             "predictions into next week's stock, orders and backlog, so each row combines several heads "
                             "and errors carry from week to week.", BODY)]
                          + table([
        ["Quantity (row)", "Measured on", "Heads that drive it most"],
        ["Stock", "All 33 items", "All of them: stock is the running balance of arrivals, good output, material used "
         "and shipments"],
        ["In transit", "Bought and in-house parts (not finished goods)", "Supplier delay and fill: how long orders stay "
         "open and how much arrives"],
        ["Receipts", "Same parts", "Supplier delay (when) and fill (how much) for bought parts; production and yield "
         "for parts from in-house lines"],
        ["Production started", "Items made in-house", "Production, and allocation (the material granted limits what "
         "can start)"],
        ["Backlog", "Finished goods", "All of them: the end of the chain, demand not shipped from finished stock"],
    ], [30, 50, 94])))
    s.append(p("Observations:", BODY))
    s += bullets([
        "<b>Open vs closed policy.</b> With the same truth, moving to the closed policy (P00's decisions given to closed loop) "
        "raises the week-13 error on in transit (9.8 to 25.3), receipts (41.8 to 71.6) and production starts "
        "(9.4 to 21.2). The floor shows almost the same rise (23.5, 68.1, 18.5), so most of it is luck changing "
        "what P00 decides, not model error: closed loop is within 2-4 points of the floor on these and on stock.",
        "<b>Backlog</b> is the one clear gap: 62.2 against the floor's 49.9 at week 8. Closed loop is still better "
        "than open loop on backlog (59.5 vs 70.4 at week 13), because P00 reacts to the shortfalls the model "
        "predicts.",
        "<b>Replay vs section 13.2.</b> Replay is better early on receipts (19.7 vs 38.4 at week 1) but much worse on "
        "backlog at week 8 (79.7 vs 47.3), because shortfalls that never happened in history default to 'wait'. "
        "The set-ups differ, so this is a rough link to the paper, not a like-for-like test."])
    s.append(p("4.2 All models, closed loop (error %, weeks 1 / 4 / 8 / 13)", H2))
    rows = [["Quantity"] + list(MODELS.values())]
    for q, label in QTY.items():
        q_ = q
        rows.append([label] + [series(mk, "closed_loop") for mk in MODELS])
    def bser(model):
        return " / ".join(f1(b[(b.run == "closed_loop") & (b.model == model) & (b.quantity == "backlog") &
                              (b.h == h)]["bias"].iloc[0]) for h in WEEKS)
    rows.append(["Backlog bias %"] + [bser(mk) for mk in MODELS])
    rows.append(["p10-p90 band holds truth"] + [" / ".join(f"{cov[(cov.model == mk) & (cov.h == h)].coverage.iloc[0]:.2f}"
                                                for h in WEEKS) for mk in MODELS])
    s += table(rows, [34, 34, 34, 34, 34], "artifacts/e1_closed_loop_shared_draws/ (closed_loop_table.csv, "
               "closed_loop_rows.parquet)")
    s.append(p("The fixed rule has one path, so its band is a single line; the floor's band is luck only. "
               "An 80% band should hold the truth 80% of the time.", SMALL))
    s.append(p("Observations:", BODY))
    s += bullets([
        "<b>HGWM has the lowest error on every quantity at week 13</b> (stock 28.9 vs 32.2 features-only and 29.4 "
        "fixed rule; receipts 71.6 vs 80.7 and 75.3; backlog 59.5 vs 63.4 and 79.5), and on all but backlog at "
        "week 8, where features-only is 1.3 points lower.",
        "<b>Every model predicts too little backlog.</b> HGWM is 24% too low at week 8 and 34% at week 13; the fixed "
        "rule is far worse (72% and 77% too low). The floor is 14% too low at week 8.",
        "<b>Uncertainty bands:</b> HGWM's p10-p90 band holds the truth 75-76% of the time at every week (target 80%). "
        "Features-only's band is too narrow, especially early (43% at week 1); the fixed rule has no spread."])
    s += draws_table()
    s += p00()
    s += observations()
    return s


def draws_table() -> list:
    s = [p("4.3 Same draws vs separate draws (closed loop, error % at weeks 4 / 8 / 13)", H2)]
    ts, tp = cl_table(SHARED), cl_table(SEPARATE)
    bs, bp = bias(SHARED), bias(SEPARATE)
    rows = [["Quantity", "HGWM same", "HGWM separate", "Features-only same", "Features-only separate"]]
    for q, label in QTY.items():
        cells = []
        for mk in ("hgwm", "features_only"):
            for t in (ts, tp):
                cells.append(" / ".join(f1(val(t, mk, q, h, "closed_loop")) for h in (4, 8, 13)))
        rows.append([label] + cells)
    cells = []
    for mk in ("hgwm", "features_only"):
        for bb in (bs, bp):
            cells.append(" / ".join(f1(bb[(bb.run == "closed_loop") & (bb.model == mk) & (bb.quantity == "backlog")
                                           & (bb.h == h)]["bias"].iloc[0]) for h in (4, 8, 13)))
    rows.append(["Backlog bias %"] + cells)
    s += table(rows, [30, 35, 35, 35, 35], "artifacts/e1_closed_loop_shared_draws/ and artifacts/e1_closed_loop/")
    s.append(p("A correction: from 21 Dec I ran each copy with its own draws instead of the same draws you asked "
               "for. The tables above use the same draws. HGWM changes little between the two; features-only is "
               "3 to 10 points worse with same draws because its copies are more alike, so 20 paths behave more "
               "like 4. Both runs use the same model versions.", BODY))
    s.append(p("Observations:", BODY))
    s += bullets([
        "<b>HGWM</b> moves by at most 4.4 points between same and separate draws (receipts at week 8); its results do "
        "not depend on the setting.",
        "<b>Features-only</b> moves by up to 10 points (receipts at week 13: 80.7 same vs 70.6 separate), and with "
        "separate draws it beats HGWM at week 13 on stock, receipts and backlog. The HGWM-vs-features-only "
        "ranking therefore depends on the draws setting, so E2 must fix one setting (same draws) and state it."])
    return s


def p00() -> list:
    s = [p("4.4 P00 test", H2),
         p("From the logged states, the planner re-decides every week of the logged run; its decisions are "
           "compared with the log.", BODY)]
    d = pd.read_csv(A / "e1_p00_test" / "p00_summary.csv")
    rows = [["Decision", "Decisions", "Match", "Match %", "Mismatch cause"]]
    cause = {"order": "actual parts use differed from plan (all 1,951)",
             "expedite (promised dates)": "true arrival date not known (all 48)"}
    for _, r in d.iterrows():
        rows.append([r.decision, f"{r.decisions:,}", f"{r.match:,}", f"{r.match_pct:.1f}%", cause.get(r.decision, "-")])
    s += table(rows, [44, 22, 18, 18, 68], "artifacts/e1_p00_test/p00_summary.csv, p00_mismatches.csv")
    s.append(p("Observations:", BODY))
    s += bullets([
        "<b>The policy code is the logged policy:</b> production plans, safety-stock boosts and expedites match the "
        "log 100%, so P00 in E1 is the policy that produced the training data.",
        "<b>Both mismatches are missing information, not code errors:</b> every order mismatch comes from actual "
        "parts use differing from plan (100% match once actual use is given), and every expedite mismatch from "
        "the true arrival date not being known, which is by design."])
    return s


def grouped(groups: list[tuple[str, list[str]]]) -> list:
    """Bold-headed bullets, each with short sub-bullets."""
    out = []
    for head, items in groups:
        out.append(KeepTogether([Paragraph(f"<b>{head}</b>", BULLET, bulletText="-")]
                                + [Paragraph(t, SUBBULLET, bulletText="\u2022") for t in items]))
    return out


def observations() -> list:
    s = [p("4.5 Observations", H2)]
    s += grouped([
        ("Closed policy vs section 13.2", [
            "Error on receipts, in transit and production starts roughly doubles.",
            "The floor (the generator re-run with fresh luck) shows the same rise, so this part is luck, not model "
            "error."]),
        ("Backlog is the real model gap", [
            "HGWM 62% vs 50% for the floor at week 8.",
            "Mainly because HGWM predicts too little backlog.",
            "Cause: in-house lots finishing late and supplier delays coming in clusters, which the operators did not "
            "model. Modelling both halved the under-prediction at week 8 (46% to 23% too low)."]),
        ("The other quantities are close to the floor", [
            "Stock, in transit, receipts and production starts are within about 3.5 points of the floor at weeks 8 "
            "and 13.",
            "Exception: production starts are 4.6 points above the floor at week 4."]),
        ("HGWM vs the baselines", [
            "HGWM beats the features-only model and the fixed-rule simulator on most quantities.",
            "It clearly beats the fixed rule on backlog (62 vs 77 at week 8)."]),
        ("Draws setting (section 4.3)", [
            "Matters little for HGWM.",
            "Costs features-only 3 to 10 points, enough to change which of the two looks better, so E2 fixes same "
            "draws."]),
        ("Weak spots", [
            "HGWM's backlog is still 24% too low at week 8, against 14% for the floor.",
            "Its p10-p90 band holds the truth 76% of the time, against the 80% it should (section 4.2)."]),
    ])
    return s


def cost() -> list:
    s = [p("5. Settings to confirm", H1)]
    s += table([
        ["Setting", "Proposed", "Note"],
        ["Lost sale", "150% of unit value per cancelled unit", "Above unit cost, as you asked."],
        ["Backlog penalty", "5% of unit value per unit-week", "Ranking also re-scored at 2% and 10%."],
        ["Overtime", "150 per overtime unit (generator setting)", "Set by the logged S&amp;OP, so the same for every "
                                                                  "policy: moves value error, not ranks."],
        ["Stress condition", "Solar pumps +60% demand in weeks 2-5, unannounced", "Forecasts unchanged."],
    ], [30, 60, 80], "config/policy_eval.yaml")
    s += [p("6. Question on the cost J", H1),
          p("J now counts holding, ordering, expediting, overtime, backlog penalty and lost sales. It leaves out "
            "purchase spend, and so also the end-of-horizon credit for stock and open orders you asked for.", BODY),
          p("The credit only makes sense together with purchase spend: buying parts swaps cash for parts, so "
            "whatever is still in stock or on order at week 13 is given back. Together they add one thing to J: "
            "the value of parts used. But J has no sales revenue, so a pump that is sold has its parts charged, "
            "while a pump left unsold is credited. Example, a pump with $100 of parts and a customer waiting at "
            "week 10:", BODY)]
    s += table([["Choice", "Added to J"],
                ["Ship it in week 10", "+$100 (parts used, no revenue)"],
                ["Leave it in backlog past week 13", "+$15 (3 weeks of backlog at 5%); the pump or its parts are credited"]],
               [60, 110])
    s.append(p("So J would favour policies that push shipments past the horizon. The options:", BODY))
    s += table([["Option", "J measures", "Issue"],
                ["A. As now", "Running costs + backlog and lost-sale penalties", "Leftover stock costs only its holding"],
                ["B. A + purchase spend - end value", "Adds parts used", "Rewards delaying shipments past week 13"],
                ["C. B + sales revenue", "Full profit (J = -profit)",
                 "Needs prices; lost sale must drop to the lost margin, or it is counted twice"]], [50, 60, 60])
    s.append(p("We suggest <b>A</b>, or <b>C</b> if you want a full profit view. The policy run will save purchase "
               "spend and end-of-horizon stock and open-order value, so any option can be scored from the same run.",
               BODY))
    return s


def status() -> list:
    s = [p("7. Status and next steps", H1)]
    s += bullets([
        "<b>40 policies:</b> only P00 has run. Running all 40 on both sides is the same run E2 needs (true and model "
        "cost per policy and start), so it runs once, after the model is frozen: about 10 hours.",
        f"<b>Freeze:</b> done, commit {FREEZE_COMMIT}; it is named in every table from E2 onward.",
        "<b>E2 first table</b> (Kendall tau with bootstrap interval, value error, regret, rank error against distance) "
        "and the stress condition by 4 January.",
        "<b>Ask:</b> could the fully learned baseline come as 5 copies, so E3's copy disagreement is comparable?"])
    return s


def files() -> list:
    s = [p("8. Where everything is", H1)]
    s += table([
        ["What", "Path (relative to the repository)"],
        ["HGWM, 5 frozen copies", HGWM_DIR + "/member_0 ... member_4"],
        ["Features-only, 5 frozen copies", FO_DIR + "/member_0 ... member_4"],
        ["E1, same draws (main result)", "artifacts/e1_closed_loop_shared_draws/: closed_loop_table.csv, "
                                         "closed_loop_rows.parquet (per part, start and week: p10, p50, p90, mean, truth), "
                                         "e1_summary.csv, backlog_table.csv, run_manifest.json"],
        ["E1, separate draws", "artifacts/e1_closed_loop/ (same files)"],
        ["Random-draws test (same vs separate, 20 paths)", "artifacts/e1_draws_test/: draws_test.csv, draws_test_by_start.csv, "
                                                     "open_orders_test.csv"],
        ["P00 test", "artifacts/e1_p00_test/: p00_summary.csv, p00_by_dataset.csv, p00_mismatches.csv"],
        ["Run parts (merged above; project folder only, not in the repository)",
         "artifacts/_e1_parts10 (models, same draws), _e1_parts9 (models, separate draws), "
         "_e1_parts8 (floors with P00's decisions given), _e1_parts6 (closed-loop floors)"],
        ["Backlog diagnosis", "artifacts/backlog_diagnosis/: chain.csv, spread.csv, swaps.csv, fixes.csv, reactions.csv"],
        ["Training scores", "artifacts/model_card/operator_metrics.csv, training_curves.csv, "
                            "artifacts/delay_refit/scores.csv, artifacts/lateness/fit.csv"],
        ["Scripts", "scripts/e1_closed_loop_check.py (E1), scripts/e2_rank_policies.py (policy runs), "
                    "scripts/backlog_diagnosis.py and _report.py, scripts/refit_delay.py, scripts/fit_lateness.py, "
                    "scripts/open_order_odds.py, scripts/model_card_metrics.py, scripts/training_curves.py, "
                    "scripts/operator_metrics_plots.py, "
                    "scripts/e1_report_pdf.py (this document)"],
        ["Policy list", "docs/policies_e1.csv (P00 + 40 policies)"],
    ], [48, 122])
    return s


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(18 * mm, 10 * mm, "HGWM - E1 closed-loop check (draft)")
    canvas.drawRightString(192 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


def main() -> int:
    story = front() + network() + code() + data_and_models() + methodology() + setup() + changes() + training() + results() + cost() + status() + files()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title="E1: closed-loop check of the logged policy (P00)",
                            author="HGWM project")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
