# HGWM: Hybrid Graph World Model for supply-chain decisions

Code, configuration and results for the Hybrid Graph World Model. This is the starting point for the
RL-CV bootcamp study: *ranking unseen ordering, expediting and allocation policies with a world model
learned from history logged under one policy*.

The method, design and results so far are described in **[HGWM_white_paper_v2.pdf](HGWM_white_paper_v2.pdf)**.
The full build and experiment log, with every acceptance rule and result, is in [docs/TASKS.md](docs/TASKS.md).

## What is here

| Folder | Contents |
|---|---|
| `src/hgwm/` | The library (details below) |
| `scripts/` | Command-line entry points: data generation, data building, training and every experiment run so far |
| `config/` | Every number the generator and the model use (no hard-coded values) |
| `tests/` | pytest suite. Tests that need generated data skip until it exists. |
| `data/pilot/` | The original 7-item pilot dataset (small; used by the tests). `data/README.md` is its data dictionary. |
| `artifacts/` | Results and trained weights of the experiments so far (see [Results](#results-already-in-artifacts)) |
| `ui/` | Network viewer: `network_viewer.html` opens in any browser and shows the network, BOM, plans and actuals |
| `docs/` | White paper source (HTML) and the build / experiment log |

### Library layout (`src/hgwm/`)

| Package | Layer | Role |
|---|---|---|
| `datagen/` | Test bed | Synthetic pump manufacturer: demand, forecasts, suppliers, lines, planning cycle (POR, S&OP), allocation, events. Gives the true answer for any scenario or policy. |
| `graph/` | L0 | Schema and compiler: master data → graph (4 node types, 6 relations), stable indices, BOM levels |
| `data/` | L0 | Loader, ETL, weekly panels, training triples, decision examples, train/validation/test splits |
| `kpi/` | L0 | KPI layer (demand, inventory, production, line, supplier, service) and plans of record |
| `encoder/` | L2 | GNN world encoder (relation-specific message passing, plan conditioning, history inputs) |
| `operators/` | L2 | Learned operator heads (allocation, production, yield, supplier delay and fill), training and evaluation |
| `transition/` | L1–L2 | World-model step: fixed bookkeeping, re-encoding, batched multi-week rollouts, ensembles, P10–P90 bands. Also `RuleOperators` (fixed-rule baseline) and `OracleOperators` (replays history exactly). |
| `policy/` | Study | Closed-loop policy evaluation (E1–E2): the policy's planner on each predicted path, cost J, distance from past practice, ranking scores |
| `scenarios/` | Test bed | What-if scenarios: applies a change to the inputs, re-runs the generator for the true effect |
| `diagnostics/` | — | Realism checks and the best-possible-score (ceiling) analysis |
| `ui/` | — | Export for the network viewer |

## Setup

Python 3.11 or later (developed on 3.12, CPU only).

```bash
pip install "numpy>=1.26" "pandas>=2.2" "pyarrow>=15" "pydantic>=2.6" "pyyaml>=6.0" "networkx>=3.2" \
            "torch>=2.2" "torch_geometric>=2.5" pytest hypothesis
pytest                      # from the repo root; pythonpath is set in pyproject.toml
```

Run scripts from the repo root (`python scripts/<name>.py`); each script adds `src/` to the path itself.

## Data: regenerate, do not download

Generated datasets are not included (about 650 MB). Regeneration is deterministic: each seed is
byte-identical on every run, so everyone works from the same data. One 5-year seed of the large network
takes about 16 s on a laptop CPU.

| Network | Config | Output | Seeds |
|---|---|---|---|
| **Large network (current results):** 10 pumps, 8 made parts, 15 bought parts, 4 lines, 12 suppliers + 2 hidden sub-suppliers, 3-level BOM | `config/data_gen_large.yaml` | `data_large/` | 8 × 260 weeks |
| 7-item reference network: 2 pumps, 2-level BOM | `config/data_gen.yaml` | `data/` | 20 × 260 weeks |
| Sub-tier variant (hidden shared cause test, Phase 6E) | `config/data_gen_subtier.yaml` | `data_subtier/` | 20 × 260 weeks |

```bash
python scripts/gen_synthetic.py --config config/data_gen_large.yaml        # -> data_large/seed_0..7
python scripts/replay_check.py  --data-root data_large --config config/data_gen_large.yaml   # bookkeeping replays history exactly
python scripts/realism_report.py --data-root data_large                    # realism table vs targets
python scripts/build_viewer.py                                             # rebuild ui/network_viewer.html
```

Demand is calibrated from a listed Indian pump maker's public revenue figures
(`config/shakti_calibration.yaml`). All other data is synthetic.

### Data rules used in every experiment

- **Training:** seeds 0–2 only (15 years of weekly history), weeks 2–182; weeks 183–221 for early stopping.
- **Scoring:** seeds 3–7, never trained on.
- **Test weeks 222–260:** untouched so far.
- All seeds share one planning policy (the logged policy). Seeds differ only in their random draws:
  demand, supplier behaviour, breakdowns and events.

## Experiments and scripts

Each script's docstring gives its exact commands, inputs and outputs.

| Script | Experiment | White paper |
|---|---|---|
| `gen_synthetic.py`, `realism_report.py` | Test bed generation and realism checks | §11 |
| `replay_check.py` | Exact accounting (G1): replay every week through the fixed bookkeeping, 0 mismatches | §13.1 |
| `build_graph_data.py`, `build_training_data.py`, `compute_kpis.py` | L0 pipeline: graph, panels, training triples, decisions, splits, KPIs | §6 |
| `fit_operators.py`, `compare_operators.py` | Learned operators vs fixed rules (G2) | §7, §13 |
| `encoder_value.py`, `ceiling.py` | Does the encoder earn its place? (G3, 7-item network); best possible score | §13.3 |
| `world_encoder.py` | World encoder on the large network vs features-only vs floor | §13.3 |
| `outlook_6g.py`, `history_signal_check.py` | History-driven operators: does history add signal? | §13.6 |
| `fit_residuals.py` | Residual pools that calibrate the rollout bands | §13.4 |
| `backtest_rollout.py` | Multi-week rollouts (1–8 weeks) from actual states, scored on history; HGWM vs features-only vs fixed rule | §13.2, §13.4 |
| `whatif_6f7.py` | What-if tests against the true generator (direct effect 6F.7, knock-on 6F.7b) | §13.5 |
| `e2_rank_policies.py` | E1–E2: every policy in `docs/policies_e1.xlsx` from every start week, on the generator and each model, closed loop; settings in `config/policy_eval.yaml` | study |
| `e2_score.py` | E2 scores: Kendall tau (bootstrap interval), value error, regret, rank error against distance from past practice | study |

## Results already in `artifacts/`

Each folder holds a `report*.json` (or `backtest_report.json` / `whatif_report.json`) with the headline
numbers, run logs, and for the model folders the trained weights (`mlp/<variant>/member_k/`, one folder
per ensemble copy).

| Folder | What it is |
|---|---|
| `operators/` | Learned operators on the 7-item network; 5 vs 20 training histories |
| `operators_6e`, `operators_6e_E`, `operators_6e_subtier` | Encoder-value tests A–E on the 7-item network (G3) |
| `operators_6f`, `operators_6f_v31` | World encoder on the large network, data v3.0 and v3.1 |
| `outlook_6g*` | History-driven operator variants. `outlook_6g_pretrain/mlp/snapshot_full/` is the world model of the rollout bands and what-if tests. |
| `rollout*` | Back-tests. `rollout_6f_bands` is the held-out report with calibrated bands. |
| `whatif_6f7`, `whatif_6f7b` | What-if results: direct effects (pass) and knock-on (not accepted: direction 0.77, band 0.62) |
| `diagnostics/` | Realism reports and ceiling tables |
| `outlook_6g_pretrain_late_only/`, `operators_6f_v31_late_only/` | **Frozen models for E1 onward** (5 copies each): HGWM and features-only, supplier-delay head retrained with early = on time |
| `e1_closed_loop_shared_draws/`, `e1_closed_loop/` | E1 closed-loop check of the logged policy, same and separate draws (`scripts/e1_closed_loop_check.py`) |
| `e1_p00_test/`, `e1_draws_test/` | E1 checks: P00 reproduces the logged decisions; same vs separate draws |
| `model_card/`, `delay_refit/`, `lateness/`, `backlog_diagnosis/`, `node_id_probe/` | Figures and tables of the E1 report (`docs/E1_report.pdf`) |

Derived data (graph tensors, panels, triples, KPIs, splits) is not included; the build scripts recreate
it from the generated datasets.

## Status for the bootcamp study

Built: the generator, the L0 pipeline, the L2 world model (encoder, learned heads, fixed bookkeeping,
re-encoding, ensembles, bands), the fixed-rule and features-only baselines, and the back-test and
what-if harnesses.

Built for E1–E2 (`src/hgwm/policy/`, `src/hgwm/datagen/policy_*.py`):

- policies as settings on the generator's own planning rules, used by both sides;
- the generator branching from saved start weeks, with paired random numbers;
- closed-loop rollouts: each week the policy's planner decides from the predicted state, including
  production plans, the plan of record the model reads, and the customers' reaction to a shortage;
- one shared cost function J, an allocation switch (learned head vs fixed rule), per-copy cost logging,
  the stress condition, the distance measure and the ranking scores.

Not built yet: the hook for the fully learned baseline, the demand model (E5), the MRP comparison (E5).

The planner (L4), MIP refinement (L3) and language layer (L5) in the white paper are specified but not
built, and are outside this study.
