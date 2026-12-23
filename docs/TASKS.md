# HGWM Task Tracker

Status legend: `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked / needs your input

Phases follow `HGWM_IMPLEMENTATION_GUIDE.md` §5. Each phase must pass its acceptance check before the next starts.
Python env: `E:\Conda\recon`.

## Roadmap overview

| Phase | Name | Milestone | Status |
|---|---|---|---|
| 0 | Scaffold & synthetic data (Shakti-shaped) | A | `[x]` accepted; revised as 0b (v2 data) |
| 0d | Planning cycle: Supply POR + monthly S&OP | A | `[x]` done; data regenerated, Phases 1/2/4/V re-validated |
| 0e | Larger fixed network for one organization (data v3, `data_large/`) | A | `[x]` built: 33 items, 8 seeds, exact replay |
| V2 | Viewer tab: plans vs actuals | — | `[x]` published (same link) |
| V3 | Viewer tab: week view (plans, position, planning KPIs) + `tx_safety_stock` | — | `[x]` built 2026-11-21 |
| 1 | L0 graph, schema, features | A | `[x]` re-accepted on all 5 v2 seeds |
| 2 | L0 data pipeline: triples, decisions, KPI layer | A | `[x]` accepted on all 5 v2 seeds |
| V | Network viewer (front end) | — | `[x]` published (private link) |
| 3 | L2 GNN encoder | A | `[x]` accepted on seed 0 (all 4 criteria) |
| 4 | L2 fixed bookkeeping (conservation backbone) | A | `[x]` accepted: exact replay of all 5 seeds |
| 5 | L2 learned operators | A | `[x]` 5R done: MLP only (no trees), trained jointly with the encoder on 20 seeds |
| 6 | L2 world-model step, re-encoding, ensembles | A | `[x]` accepted: exact re-encoding + oracle rollouts; back-test done |
| 6E | Does the encoder earn its place? Tests A–D (leak, ceiling, hidden shared cause, shuffled graph) | A | `[x]` A–E done: encoder fails DR; no-encoder (A) is the default |
| 0f | Patterns that build up over time (data v3.1) | A | `[~]` built; verdict to record |
| 6F | World encoder: rich z_t (history, decisions), conditioned on the plan; on `data_large` | A | `[~]` approved, in progress (6F.8, 6F.8b, 6F.7 done) |
| 6G | History-driven learned operators: supplier risk, common causes, demand, backlog, lines, planner behaviour, plan reliability | A | `[~]` approved, in progress |
| S | Bootcamp study E1–E5: ranking unseen policies (Sreedath) | — | `[~]` E1 done 2026-12-22, model frozen (commit `99958dc`); E2 next |
| 7 | Operator training | A | `[ ]` |
| 8 | Exogenous generators | B | `[ ]` |
| 10 | Behavior prior (built before 9) | B | `[ ]` |
| 9 | Planner: envelope, candidates, simulate, rank | B | `[ ]` |
| 11 | Validation, metrics, acceptance gates | B | `[ ]` |
| 12 | SLM interface + serving | C | `[ ]` |
| 13 | Optional: MIP, RL, RCA/monitoring/MEIO, new operators | D | `[ ]` |

Milestones: **A** world model works · **B** planner recommends · **C** natural language in/out · **D** extensions.

## Open items (as of 2026-11-24)

**Just done, not accepted**
1. 6F.7b Supplier delay (2026-11-24): the delay is now exact, but the knock-on misses the bar (direction
   0.77, band 0.62). Cause: rationing of the scarce part between items (M1 vs M2) is wrong in all
   three models. Next: improve rationing of a shared scarce part, then re-run.

**Phase 6F — world encoder (in progress)**
2. Rationed allocation still worse than model A (9.07 vs 8.26 units, held-out); production, yield and
   delays are on par or better. 6F.7b shows this is what limits supplier-delay what-ifs.
3. 6F.5 final comparison with 5 copies (DF3; all runs so far used 3).
4. 6F.6 diagnostics not done: F1 probes (does z_t hold recent lateness, demand trend, decisions in
   force), F2 training health, F3 direct-training check; reports to `artifacts/diagnostics/encoder_6f/`.
5. Recorded 6F verdict (acceptance asks for one).
6. Bands (6F.8b): stock at 1 week still narrow (65%); option not tried — central estimate from the
   noiseless paths, band from the noisy paths.
7. What-if weak spots (6F.7): Line2 outage knock-on to pump shipments / backlog (direction 0.59 / 0.65)
   and Line2 stock bands (37%).

**Phase 6G — history-driven operators (in progress)**
8. History version does not beat snapshot-only on G1–G4 (acceptance not met).
9. G2 hidden common causes unresolved: no anticipation of a follower supplier's episode.
10. 6G.5 viewer "risk outlook" panel in the Week view.

**Phase 0f — data v3.1**
11. All tasks built; record the verdict (cancellations meet the history bar only with the compact
    summaries, +6.2%) and close.

**Housekeeping**
12. Full test suite across all folders not re-run since 6F.8 (datagen 119, transition and scenario
    tests pass).
13. ~~Git~~ — the repository is the `Vizuara/` subfolder (public GitHub); freeze commit `99958dc`.

**Not started**
14. ~~Closed-loop rule policy in the rollout~~ — built for the study (E1, 2026-12-22): the generator's
    planner runs on each predicted path (`src/hgwm/policy/`). Action comparison (Phase 9) still open.
15. Phase 7 training: 7.1 multi-week rollout training, 7.2 baselines, 7.3 encoder size, 7.4 overfitting
    controls, 7.5 encoder value re-check; 7.6 / 7.7 largely covered by 6F.8b (residual bands, sampled
    open orders) — confirm and close.
16. Phases 8 (exogenous generators), 10 (behaviour prior), 9 (planner), 11 (validation gates),
    12 (SLM interface + serving), 13 (optional).
17. Open decisions below: planner cost parameters and limits (9), GPU for SLM fine-tuning (12),
    experiment tracking MLflow / W&B (7).

---

## Phase 0 — Scaffold & synthetic data `[x]`

Agreed defaults (2026-11-19): A = conventional pump (steady), B = solar pump (lumpy, tender-driven);
keep Shakti seasonality/volatility, damp trend to 10–20%/yr; keep planted events + add real 2021–25-like
events, varied per seed; 260 weeks × 5 seeds.

- **0.1 Research Shakti demand** `[x]` — annual revenue by customer type FY21–FY25, quarterly FY23/FY25/FY26 (+Q4FY22, Q4FY24). A-proxy (export+other) ~16%/yr steady; B-proxy (govt/PM-KUSUM) ~33%/yr, lumpy, FY23 dip, Q4 strongest. Revenue only → shape used, volumes scaled to the pilot.
- **0.2 Scaffold** `[x]` — folders, `pyproject.toml`, pytest runs from the project root.
- **0.3 Calibration config** `[x]` — `config/shakti_calibration.yaml`, `datagen/calibration.py`. A growth 16.4%/yr (kept), B 33%/yr → 20%/yr; B quarterly factors Q1 0.90 · Q2 0.98 · Q3 0.91 · Q4 1.21.
- **0.4 Generator config** `[x]` — `config/data_gen.yaml` + `datagen/config.py` (pydantic, cross-reference checks, weeks/seeds overrides).
- **0.5 Demand + forecast** `[x]` — `datagen/demand.py`; forecast uses past demand only; bias A 0.96–0.97, B 1.02–1.03.
- **0.6 Event calendars** `[x]` — `datagen/events.py`; seed 0 = 26 reference events; seeds 1–4 = 19–25 randomized events; capacity expansion per seed.
- **0.7 Weekly simulation** `[x]` — `datagen/state.py`, `operations.py`, `simulate.py`; all old bugs fixed; rationing, throughput loss, expedites; conservation enforced every SKU-week (run fails otherwise).
- **0.8 Writers** `[x]` — `datagen/writers.py`, `generate.py`; identical columns to the pilot dataset + 4 extra files + manifest.
- **0.9 CLI** `[x]` — `scripts/gen_synthetic.py`.
- **0.10 Tests** `[x]` — `tests/datagen/` (57 tests): calibration, config, events, demand, conservation, capacity, yield, allocation, backlog, availability, OTIF, price step, bias, expedites, determinism, schema, Phase 1 integration.
- **0.11 Generate + validate** `[x]` — `data/seed_0..4/` written. Tuning: Line 2 380 → 640 (needs ~2× Line 1), congestion loss 0.06 above 92%, expedite trigger 1.0 × SS. Result: 0–1 backlog weeks outside events per seed; peak utilization 0.92–0.94; 23–42 expedites; regeneration byte-identical.
- **0.12 Code review** `[x]` — self-review (no code-reviewer agent available in this session); fixed: calibration must cover every finished SKU.
- **0.13 Data README** `[x]` — `data/README.md`.

**Acceptance (guide):** met — 5 seeds × 260 weeks written; loads with expected row counts; planted events visible (availability dips to configured levels, OTIF lower in unreliable windows, steel step, demand spikes); backlog ≈ 0 outside events.

---

## Phase 0b — Realism revision `[x]` done 2026-11-19 (all seeds regenerated, generator v2)

**Results (5 seeds):** forecast accuracy A 60–62%, B 59–63% (lags 1–13 kept); fill rate
93–98%, lost sales 0.2–0.5%, all three backlog fates present (A cancels mainly Q1/Q3,
B lapses in Q4, B lumps at quarter ends); ~19–20% of SKU-weeks above 1.5 × (SS + 1 wk)
(bought-part lot sizes + finished goods after dips/pauses); POs 5–12% early / 69–82%
on time / 11–21% late, quoted LT moves (re-quotes) and drifts; 35–86 make lots
finished late from Line 2 overload. 114 tests pass, coverage 97%.

**Changes made while tuning (beyond the plan):**
- Components and bought parts are planned by MRP from the frozen pump plans (planning
  them from the pump forecast left fill rate at 64–80%).
- Capacity raised for the noisier demand: Line 1 220 → 340, Line 2 460 → 700.
- Over-reaction only on a real stock-out (≥ 10% of the week short), no re-trigger while
  active, 10-week cool-down. Patience: A 0 weeks (walks away), B 2 weeks.
- `po_id` appended to `tx_purchase_orders` / `tx_goods_receipts` (re-quotes made the old
  match key ambiguous); ETL matches on it when present.
- Pipeline buckets fixed at L = 8 in `config/network.yaml` so every dataset has the same
  feature set (ns 28, res 6, sup 11, dem 3).
- Phase 1 "cover falls in spikes" check now uses unannounced spikes ≥ +30%: with ~45%
  weekly noise smaller spikes are indistinguishable from normal variation.

Your requirements: forecast accuracy ≈ 60% (1 − WMAPE, one-week-ahead forecast); backlog
that ships on time, in a lump, or is cancelled depending on the time of year; realistic
excess inventory; supplier lead-time variation (agreed vs actual).

- **0b.1 Forecast** `[x]` — planners forecast from history (level + trend smoothing ×
  known seasonal profile), not from the true curve; forecasts at lags 1–13 in
  `tx_forecast_snapshots.csv` (`tx_demand.forecast` = lag 1); weekly demand noise and an
  autocorrelated judgement error tuned to ≈ 60% accuracy; bias A 0.97 / B 1.03 plus
  optimism during B execution pauses; some spikes/tenders announced ahead.
- **0b.2 Backlog behaviour** `[x]` — each shortfall becomes a backlog lot that ships
  on time, is deferred to a quarter-end lump, or is cancelled after a patience period;
  mix by SKU × fiscal quarter in config; new `tx_backlog.csv` (backlog ledger, conserved).
- **0b.3 Excess inventory** `[x]` — (s,S) with EOQ order quantities, MOQs and lot
  multiples for bought parts; production batch multiples; frozen production plan
  (Line 1: 2 weeks, Line 2: 1 week); safety stock sized from observed forecast error;
  planners over-react after a stock-out (+50% safety stock for 10 weeks).
- **0b.4 Supplier / make lead time** `[x]` — re-quoted lead times
  (`tx_supplier_quotes.csv`; promised date follows the quote, master data stays stale);
  lead-time drift events; lateness more likely for large orders; occasional early
  delivery; castings/impellers take +1 week when Line 2 is overloaded
  (`tx_production_orders.csv`: planned vs actual completion).
- **0b.5 `started` in `tx_allocation`** `[x]` — (Phase 2 item 2.0, folded in to avoid a second regeneration).
- **0b.6 ETL/loader updates** `[x]` — new optional tables; WIP from production orders;
  quoted lead time as a supplier feature; pipeline buckets sized from the data.
- **0b.7 Tests + regenerate + revalidate Phase 0 and Phase 1** `[x]`

## Phase 0c — Line stoppages `[x]` done 2026-11-19 (all seeds regenerated)

- **0c.1 Outage events** `[x]` — new `line_outage` event (capacity cut by a share for N weeks):
  festival shutdown (Diwali week, both lines at 50%, every seed, known 8 weeks ahead);
  planned maintenance (1 week per line per fiscal year in the monsoon low season, known
  12 weeks ahead); unplanned breakdowns (1–2 weeks, 50–100%, not known); power cuts /
  labour shortage (1–3 weeks, 15–30%, summer quarter, not known).
- **0c.2 Planning response** `[x]` — plans capped at the capacity planners know about;
  pre-build ahead of announced outages (4-week look-ahead); unannounced outages cut the
  frozen plan at execution (`tx_allocation.limiting_material = "capacity"`).
- **0c.3 Data** `[x]` — `tx_capacity.nominal_capacity` stays installed capacity; new
  appended column `available_capacity`; outages listed in `events_ground_truth.csv`.
- **0c.4 ETL** `[x]` — line features: available capacity, outage share, utilization vs
  available (so a stopped line counts as binding).
- **0c.5 Tests + regenerate + revalidate Phase 0/1** `[x]` — 124 tests pass (97% coverage); per seed 19–21 outages (10 maintenance, 5 festival, 4–6 unplanned), 28–32 line-weeks reduced, 10–12 fully down, 5–8 frozen plans cut; Phase 1 reconciliation clean; line features now 8 (available capacity, outage share). Random breakdowns are placed around planned outages.

## Phase 0d — Planning cycle: Supply POR + monthly S&OP `[x]` — approved and done 2026-11-20

Approved:
- **Supply plan of record (POR):** 13 weeks, rolled weekly.
- **S&OP:** rule-based and monthly, with levers reallocate / expedite / overtime / trim / raise, plus planner
  judgement. No demand shaping: actual demand stays exogenous.
- **Timing:** done now, before Phase 3. The data is regenerated and every downstream phase re-validated.

Keep three plans separate:
- **DP forecast** (unconstrained), on which forecast accuracy is measured;
- **S&OP consensus** (agreed / constrained);
- **actual demand.**

- **0d.1 Supply POR** `[x]` — `datagen/por.py`. Every week, after planning, project 13 weeks ahead
  (read-only, from what planners know). For each SKU and week it gives:
  - requirement: the consensus plan for pumps; parents' planned starts × qty-per for parts (MRP);
  - planned starts: firm inside the frozen window, planned beyond it, in whole batches and capped
    at known capacity (announced stoppages, active overtime);
  - planned receipts: WIP, open POs at their promised week, and planned orders from (s,S) with
    EOQ / MOQ / lot rules;
  - projected available balance.

  It also gives planned load vs known capacity per line and week. Output: `tx_supply_plan.csv` and
  `tx_supply_plan_lines.csv`.
- **0d.2 Monthly S&OP** `[x]` — `datagen/sop.py`, at the last week of each month:
  - **Gap check:** project with the unconstrained forecast and find each SKU's projected shortfall.
  - **Levers**, cheapest first, each applied with planner-judgement probability:
    - reallocate rationing priority to the SKU with the larger shortfall value;
    - expedite the next open PO of a short material (orders placed before this week);
    - overtime: +x% capacity on a binding line for N weeks, at a cost;
    - trim the consensus by the residual shortfall (capped);
    - raise the consensus to build ahead of a forecast ramp when capacity is spare.
  - **Effect on planning:** the consensus becomes an adjustment on the weekly forecast that planning
    and MRP use until the next cycle.
  - **Output:** `tx_sop_cycles.csv`, `tx_sop_decisions.csv`, `tx_consensus_snapshots.csv`. Overtime is
    added to `tx_capacity.available_capacity` (new column `overtime_capacity`); S&OP expedites appear in
    `tx_expedites` (new column `source`).
- **0d.3 Generator wiring + config** `[x]` — a new `sop` / `planning` config section, state fields
  (consensus adjustment, overtime, priority boost), a new random stream `sop` (existing streams keep
  their numbers), writers and loader.
- **0d.4 Tests** `[x]`
  - POR: firm part = frozen plan; balance arithmetic; capacity respected.
  - S&OP: runs only at month ends; levers fire only with a shortfall; trim ≤ cap; consensus ≠ forecast
    only after a decision.
  - All existing bands still hold: forecast accuracy ≈ 60%, fill 88–99.5%, excess, OTIF.
  - No feedback loop: fill rate does not fall vs the previous data.
- **0d.5 Regenerate + re-validate** `[x]` — regenerate 5 seeds; rebuild Phase 1 graph data, Phase 2
  triples / decisions / KPIs, and confirm the Phase 4 exact replay.
- **0d.6 KPIs** `[x]` — `kpi/plans.py`:
  - plan vs actual at lags 1 / 4 / 8 / 13 for the DP forecast, the S&OP consensus, POR production
    (planned start vs started) and POR receipts (planned vs received);
  - component forecast = planned requirement vs actual consumption;
  - POR stability (week-over-week change);
  - S&OP lever counts and costs; accepted (trimmed) shortfall.

**Results (0d):**
- **Generator 2.1.0:** new modules `datagen/por.py` and `datagen/sop.py`; the new random stream `sop` is
  appended, so existing streams keep their numbers.
- **Data:** 5 seeds regenerated.
  - Forecast accuracy is unchanged at 59–63% (the DP forecast is untouched).
  - Fill rate 91.4–97.0%, against 91.7–97.1% before: no feedback loop; seed 3 improved from 93.4% to 96.0%.
  - Every seed has 60 S&OP cycles. Decisions per seed: 19–26 raises, 0–8 trims, 5–10 expedites,
    3–8 overtime, 0–6 reallocations.
- **Seed 0 plans vs actuals:**
  - DP forecast accuracy: 60% one week ahead, 52% thirteen weeks ahead.
  - The consensus tracks it within a point.
  - Planned starts are 84–97% accurate one week ahead (the frozen plan, cut by rationing and
    throughput) and about 54% four weeks ahead.
  - Plan nervousness is 22–25% week over week.
  - Purchase receipts are lumpy because of MOQs, so their 13-week accuracy is negative.
- **Re-validated on the new data:**
  - Phase 1 graph (line features 8 → 9: `overtime_capacity`, start-known), with a clean reconciliation;
  - Phase 2 triples, decisions and KPIs;
  - the Phase 4 exact replay, including the S&OP expedites;
  - the viewer.
- **Tests:** 249 pass (1 skipped), 97% coverage; `tests/datagen/test_planning_cycle.py` has 9 tests.

**Notes:**
- Overtime and S&OP reallocation are planner decisions. The Phase 9 planner will control them, so
  Phase 2 actions will gain them when the planner's action set is fixed.
- The `reallocate` quantity is the priority factor, not units.
- Order push-out was left out, because it would need purchase orders to be re-dated.

## Phase 0e — Larger fixed network for one organization (data v3) `[x]` — approved and built 2026-11-22 (DL1–DL3 as recommended)
**Why:** on the 7-item network a few hand-made ratios capture almost every cross-item effect, so the
encoder cannot show value (Phase 6E). A real pump maker has many pumps sharing parts, lines and suppliers.
One fixed, larger network, the same for all seeds, lets us test the encoder where hand-made inputs stop
being practical. Seeds still differ in demand, events and supplier behaviour. No new launches,
phase-outs or supplier changes (network fixed, decided 2026-11-22).

**Proposed network** (within the agreed ranges; names final at 0e.1):

| | Count | Detail |
|---|---|---|
| Finished pumps | 10 | 6 agri (A + 5 variants by power), 4 solar / govt (B + 3 variants) |
| Made components | 8 | 3 castings, 2 impellers (each shared by 4–6 pumps), 2 motors (wound in-house), 1 solar controller |
| Bought parts | 15 | steel bar, pig iron, copper wire, stampings, 2 bearings, 2 seal kits, shafts, fasteners, cable, capacitors, electronics board, 1 bought large motor, packaging |
| Lines | 4 | Line1 agri assembly, Line3 solar assembly, Line2 casting & machining, Line4 motor winding |
| Suppliers | 12 | several serve 2–3 parts; 2 hidden sub-suppliers each feed 2–3 suppliers (generator only, never published) |
| BOM levels | 3 | pump → motor / casting → copper wire / steel |

Shared structure the encoder has to read: impellers and castings shared across pump families, Line2
feeding both assembly lines, multi-part suppliers, hidden sub-suppliers behind several suppliers.

**Tasks:**
- 0e.1 **Network config** `config/data_gen_large.yaml`: items, BOM, lines, suppliers, lots, batches,
  yields, priorities, frozen weeks, capacity expansion and maintenance per line. A and B keep their
  Shakti calibration; the other pumps reuse their family's demand pattern (agri monthly / govt
  quarterly) at their own volume, noise and forecast bias.
- 0e.2 **Generator: suppliers serving several parts.** One supplier's availability, OTIF and lead-time
  events hit all its parts together (today each supplier serves one part).
- 0e.3 **Generator: hidden sub-suppliers in config** (generalises the 6E test-C option): episodes cut the
  real deliveries of every supplier they feed, 2–3 weeks apart; published OTIF unchanged.
- 0e.4 **Generator: group targets for events.** Reference and random calendars name groups (agri pumps,
  solar pumps, any line, any supplier) instead of A / B / Line1 / S4. The seed-0 reference calendar is
  mapped onto the new network (e.g. "S4 motor shortage" → the motor supplier).
- 0e.5 **Generate** 8 seeds into `data_large/` (current `data/` stays as the 7-item reference).
  **Training-data rule (user, 2026-11-22):** models train on at most 15 years = 3 seeds (seeds 0–2,
  time split inside each as now). Seeds 3–7 are scoring-only, never trained on.
- 0e.6 **Realism checks** per seed, with targets: line utilisation peaks 85–95%; pump fill rate 90–97%;
  supplier OTIF 75–90%; 1-week forecast accuracy ~60%; rationed allocation rows ≥ 10% (today ~3%);
  every shared part, line and supplier actually binds in some weeks. Report in TASKS.md.
- 0e.7 **Pipeline re-run** on `data_large`: Phase 1 graph build, Phase 2 triples / KPIs, Phase 4 exact
  replay, KPI layer. All must pass as on the 7-item data.
- 0e.8 **Viewer:** automatic layered layout (suppliers → parts → components → pumps → customers) for
  networks without hand placement; a dataset picker entry for the large network.
- 0e.9 **Tests:** multi-part suppliers, sub-supplier cuts, group targets, config validation, and the
  7-item data regenerating byte-identically (no change to the reference).

**Results (2026-11-22):**
- **Generator 3.0.0** (`src/hgwm/datagen/`):
  - suppliers can serve several parts (`supplies: [D, L]`); one row per part in `mdm_suppliers`, one
    `supplies` edge per part; readers (loader key, ETL, KPIs, known tables, graph, viewer) updated;
  - hidden sub-suppliers in config (`subsuppliers:`): each episode caps the real OTIF of every supplier
    it feeds, 2–3 weeks apart; only `diagnostics_subtier.csv` records them (published tables unchanged);
  - event targets may name groups (`groups: agri / solar / steel_chain`), expanded at load;
  - pumps can follow a family's Shakti demand curve (`demand.calibration_family`);
  - **joint rationing:** lines making finished goods run as one group, parts lines as another; a scarce
    part is rationed across every product of the group (before: line by line, first line wins). With one
    line per group (7-item network) the output is byte-identical (checked on seed 0, and by a test).
- **Network** `config/data_gen_large.yaml`: 10 pumps (6 farm on Line1, 4 solar on Line3), 8 made
  components (Line2 castings / impellers, Line4 motors / solar controller), 15 bought parts, 4 lines, 12
  suppliers (S4, S5, S6 serve two parts each), 2 hidden sub-suppliers (steel billet mill → S1, S7, S4;
  copper rod mill → S3, S12). Castings, impellers and motors are each shared by 3–6 pumps across both
  assembly lines. Graph: 33 items, 4 lines, 12 suppliers, 10 demand nodes.
- **Data:** `data_large/seed_0..7` (seed 0 = reference calendar mapped onto the network; 62–72 events per
  seed). **Training rule:** seeds 0–2 only (15 years); 3–7 scoring only.
- **Realism** (`scripts/realism_report.py`, `artifacts/diagnostics/realism_data_large.json`):

  | Seed | Peak util (p95) | Fill rate | Supplier OTIF | Fcst acc. 1 wk | Rationed rows |
  |---|---|---|---|---|---|
  | 0 | 0.91 | 92.2% | 79% | 56% | 13.1% |
  | 1 | 0.91 | 94.1% | 84% | 58% | 9.5% |
  | 2 | 0.90 | 95.2% | 83% | 57% | 9.5% |
  | 3 | 0.90 | 95.9% | 81% | 58% | 11.1% |
  | 4 | 0.88 | 96.0% | 87% | 58% | 8.9% |
  | 5 | 0.88 | 95.3% | 83% | 57% | 11.2% |
  | 6 | 0.91 | 91.7% | 81% | 57% | 12.5% |
  | 7 | 0.91 | 94.4% | 85% | 57% | 11.7% |
  | 7-item ref. | 0.92 | 91.5% | 70% | 61% | 7.5% |

  - Every shared part binds in every seed; every line's plan sees load above capacity 1–4 weeks ahead in
    8–44 weeks per seed (the "≥ 98% used" check was replaced: planners cap plans at capacity and
    throughput is ~98.5%, so no line, including the 7-item ones, ever reaches 98%).
  - Rationed rows: mean 10.9%; seeds 1, 2, 4 at 8.9–9.5% (target ≥ 10%), left as is rather than tuned.
- **Pipeline on `data_large`:** Phase 1 graph build consistent with master data (8 seeds); Phase 2 triples
  (4,662 production labels per seed, 404–583 rationed; ~1,290 lead-time labels); KPIs; **Phase 4 exact
  replay: 0 mismatches, 8 seeds × 260 weeks × 33 items** (`scripts/replay_check.py`). Artifacts in
  `artifacts/data_large/{graph,triples,decisions,splits,kpi}`.
- **Viewer** (same link, version 7, 8.2 MB): dataset picker adds "Large network · seed 0"; the network
  map uses an automatic layered layout (suppliers → parts → components by line → pumps by line →
  customers, compact cards); the 7-item network keeps its hand-placed map.
- **Tests:** `tests/datagen/test_large_network.py` (7), `tests/ui/test_large_viewer.py` (2). Full suite green
  (exit 0), coverage 98%.

**After 0e (separate approval):** re-run the 6E comparison (encoder vs no encoder, held-out seeds 15–19)
on `data_large`, then Phase 6F (is the information in z, is the encoder trained properly, action layer).

**Decisions needed:**
- DL1: the network in the table above. *Recommended: as proposed.*
- DL2: dual sourcing (one part from two suppliers) — not in this phase; today's code assumes one
  supplier per part everywhere (generator, graph, operators). *Recommended: defer.* Multi-part suppliers
  and hidden sub-suppliers give the shared-supplier effects without it.
- DL3: keep `data/` (7-item) as the reference and put the new data in `data_large/`.
  *Recommended: yes.*

**Acceptance:** 20 seeds in `data_large/`; realism checks met; Phases 1/2/4 pass; viewer shows the large
network; 7-item data unchanged; full suite green.

## Phase V2 — Viewer tab "Plans vs actuals" `[x]` — approved and published 2026-11-20
- **V2.1 Export** `[x]` — per SKU, week and lag (1, 4, 8, 13): DP forecast, consensus, POR planned
  starts / receipts / requirement, and the matching actuals. S&OP cycles and decisions.
- **V2.2 Tab** `[x]` — a second tab with a SKU picker (all 7) and a lag selector:
  - **Forecast vs actual:** demand for pumps; planned requirement vs consumption for parts.
  - **Supply POR vs actual:** starts, receipts and projected balance.
  - **S&OP consensus vs actual:** S&OP decisions marked on the timeline.
  - **Accuracy tiles** per view (1 − WMAPE, bias).
  - A full-history chart with a brushable week window.
- **V2.3 Tests + publish** `[x]` — exported plan values equal the snapshot tables; republish to the
  same link.

**Results (V2):**
- **Republished** to https://claude.ai/artifact/YRagRKy7A5U8ADw5iMxzy4 (version 2, 3.1 MB).
- **The new tab:**
  - pick any of the 7 items and a lag (1 / 4 / 8 / 13 weeks);
  - choose a window: all weeks, a fiscal year, or ±26 weeks around the selected week.
- **Charts:**
  - DP forecast vs demand, or planned requirement vs use for parts;
  - POR planned starts and receipts vs actual, and projected vs actual stock;
  - DP forecast vs consensus vs demand, with S&OP decision markers and a decisions table;
  - the 13-week plan of record made in the selected week, next to what happened.
- **Behaviour:** accuracy and bias are recomputed for the chosen window; clicking a chart moves the
  selected week.
- **Network tab:** line boxes show overtime, and the weekly summary has an "S&OP: …" sentence in
  cycle weeks.
- **Tests:** 3 new tests in `tests/ui/`, covering POR and DP snapshots against the tables, the S&OP
  record, and overtime kept apart from stoppages.

## Phase V3 — Viewer tab "Week view" `[x]` — approved and built 2026-11-21
Goal: for one selected week, see the forward-looking plans, the closing position and the planning KPIs on
one page. Agreed: open POs shown as one bucket (the data has no ship date), WIP for made items, KPIs for
the week plus the trailing 13 weeks, safety stock as set that week (it is re-sized from forecast error).

- **V3.1 Generator: `tx_safety_stock`** `[x]` — generator 2.2.0 writes how each week's safety stock was
  set: σ (RMSE of the last 26 weeks' 1-week forecast errors, exploded to parts), protection weeks, z,
  base = ⌈z·σ·√weeks⌉, boost (+50% for 10 weeks after a stock-out), effective SS, review week.
  - All 20 seeds regenerated: every existing table byte-identical; only the new table and the manifest
    are added. Downstream artifacts (graph, triples, models) are unaffected.
- **V3.2 Export** `[x]` — `src/hgwm/ui/week_view.py`: firm receipts, supply plan by line (load, planned
  capacity, unmet load), production orders, the safety-stock basis, and weekly KPI components from the
  Phase 2 KPI layer (per item, supplier and line; plan accuracy at 1 and 4 weeks ahead).
- **V3.3 Tab** `[x]` — third tab "Week view", driven by the shared week slider:
  - **Demand plan:** DP forecast and the S&OP consensus in force for the next 13 weeks (cells shaded
    where S&OP trimmed or raised), plus the latest S&OP cycle and its levers.
  - **Supply plan of record:** projected stock for all items (amber below SS, red short), and the full
    plan for a chosen item: requirement, planned starts, planned receipts / output, firm part,
    projected stock, safety stock.
  - **Production plan:** per line, planned capacity, planned load, load not covered, planned starts per
    item; production orders started in the week.
  - **Position at week end:** on hand, backlog, safety stock (with change vs last week), gap to SS,
    cover, open POs, WIP, status, and how SS was set; open-PO list (overdue / due) and WIP list.
  - **Planning KPIs** (week and trailing 13 weeks):
    - Demand: DP forecast and consensus accuracy and bias at 4 weeks ahead, fill rate, missed demand.
    - Supply: supplier OTIF and in full, delay vs promise, receipts vs plan, MRP requirement accuracy,
      open PO value, expedites and their cost.
    - Inventory: items below SS or stocked out, inventory and excess value, lowest cover, oldest backlog.
    - Production: schedule adherence, output vs plan, attainment, scrap, utilisation, and bottleneck /
      outage / overtime weeks per line.
  - "Show what actually happened" switch adds hindsight rows; deep link `#week-s0-w182`.
- **V3.4 Tests + publish** `[x]` — `tests/ui/test_week_view.py` (14 tests): SS table equals the published
  weekly SS and follows its formula; plans, production orders and KPI components equal the tables and
  the KPI layer; the page's open-PO rule reproduces `tx_pipeline`; consensus in force = POR requirement
  for the pumps (100% of published snapshots). Republished to the same link. Full suite green, coverage 98%
  (`hgwm/ui/week_view.py` 96%).

**Notes:**
- `tx_consensus_snapshots` is written only in S&OP cycle weeks; the consensus in force every week is the
  pumps' requirement in the supply plan, which matches every published snapshot.
- **Review changes (versions 4–6):**
  - Top table = DP forecast, supply plan (POR planned output, agreed with the factory from materials and
    line capacity) and S&OP consensus. POR projected stock is not shown there.
  - New **Supply & demand** table (own item picker, all 7 items), "Now" column + 13 weeks:
    - demand = backlog (past due) + S&OP consensus for pumps (switch: DP forecast) or MRP requirement for parts;
    - supply = on hand + open orders (firm: POs placed at their promised week, WIP, frozen production)
      + planned orders (rest of the POR supply);
    - cumulative demand, cumulative supply, difference, difference − safety stock.
    - The difference equals the POR projected stock (checked on the page and by a test; holds in all
      118,300 plan rows of seeds 0–4 within 0.02).
  - S&OP rule (answered): the consensus should be constrained cumulatively, not as a weekly min(demand,
    POR): stock carries over between weeks. The generator trims only the cumulative shortfall left after
    supply levers, capped at 20% of a week's forecast.
- **Data finding (open, not a task yet):** the S&OP consensus equals the DP forecast in 96.5% of plan
  cells (seed 0). The generator only trims when supply is short, capped at 20% of a week's forecast and
  landing in the first 1–2 weeks, or raises the first 4 weeks ahead of a ramp; beyond 4 weeks ahead it
  almost never differs. Real consensus plans differ more (sales judgment, bias, spread-out trims).
- `mdm_inventory_policy.safety_stock` is the week-1 value only; the weekly value was always in
  `gnn_node_week_features` and is now explained by `tx_safety_stock`.

## Phase 0f — Patterns that build up over time (data v3.1) `[ ]` — approved 2026-11-23, in progress
**Why (6G finding, 2026-11-23):** the generator draws most outcomes fresh each week (supplier
lateness from a fixed OTIF, backlog fate from a fixed mix, demand noise), so recent history adds
almost nothing beyond the current state: gradient boosting with vs without history changes the
error by < 4% on 15 of 17 outlook targets (`scripts/history_signal_check.py`). Real supply chains
have memory: suppliers go through good and bad patches, demand runs above or below forecast for
weeks, customers who were let down cancel sooner, overloaded lines wear. Same fixed network.

| # | Pattern | Mechanism (generator) | Setting in `data_gen_large.yaml` |
|---|---|---|---|
| H1 | Supplier reliability drifts | each supplier's real OTIF = sigmoid(logit(base) + x_t), x_t an AR(1) process (weekly persistence 0.95, ~13-week half-life); events still cap it | `operations.supplier.reliability_drift: {rho: 0.95, sd: 0.6}` |
| H2 | Demand bias persists | part of each pump's demand noise becomes a persistent AR(1) bias (persistence 0.9); total variance unchanged, so forecast accuracy stays near target | `demand.persistence: {rho: 0.9, share: 0.4}` |
| H3 | Stronger, more frequent sub-supplier episodes | 3–5 episodes per sub-supplier, OTIF 0.35–0.50, 6–10 weeks, followers 2–4 weeks apart | `subsuppliers` |
| H4 | Customers remember | the cancel share of a pump's shortfall rises with its shortfall weeks in the last 8 weeks: cancel × (1 + 2 × share of short weeks), taken from "waits" | `demand.customer_memory: {weeks: 8, cancel_gain: 2.0}` |
| H5 | Lines wear | lot stretch also happens after sustained overload: wear = EWMA of overloaded weeks (decay 0.85); P(stretch) += 0.5 × wear | `operations.make_lt_stretch: {wear_decay: 0.85, wear_probability: 0.5}` |

**Tasks:**
- 0f.1 Generator 3.1.0: H1–H5 as optional settings (off = today's behaviour; the 7-item data
  stays byte-identical); two new random streams appended (existing streams keep their numbers);
  new state: recent shortfall weeks per pump, wear per line.
- 0f.2 Regenerate `data_large` (8 seeds; old data kept in `data_large_v300/`); realism report
  within the 0e targets (fill 91–96%, supplier OTIF 79–87%, forecast accuracy ~56–58%, rationing
  9–13%); exact replay check; rebuild graph / triples / decisions / kpi artifacts.
- 0f.3 History-signal check on the new data: history must now help on G1, G3, G4 and G5.
- 0f.4 Re-run 6F (world encoder vs model A) and 6G (history vs snapshot, G2) on the new data.

**Acceptance:** realism targets met; the 7-item data unchanged; gradient boosting with history
beats it without on supplier risk, demand bias, cancellations and late lots on seeds 3–7.

**Progress (2026-11-23):**
- Built 0f.1 (generator 3.1.0): H1–H5 + **H2b forecast-bias drift** (added after a check: Holt
  smoothing absorbed the demand bias, so actual / forecast barely persisted - 4-week correlation
  0.08). New streams `supplier_drift`, `demand_persistence`, `forecast_bias`; state
  `recent_short`, `line_wear`. 7-item data and the v3.0 large data regenerate byte-identical with
  the settings off. Tests: `tests/datagen/test_history_patterns.py` (6); all 119 datagen tests pass.
- Tuning to the realism targets: OTIF baseline 0.92 -> 0.94 and drift sd 0.5 (mean OTIF ~unchanged);
  H2 milder (persistence 0.85, share 0.25); safety-stock z 2.05 -> 2.4 (errors now persist, so the
  sqrt(weeks) rule under-protects; z 2.6 overshot fill and cut rationing below 8%); H2b sd 0.2.
- 0f.2 data v3.1 in `data_large` (v3.0 kept in `data_large_v300/`, artifacts in
  `artifacts/data_large_v300/`): fill 91.1–96.6%, OTIF 77–87%, forecast accuracy 55–59%, rationing
  8.3–12.9% (3 seeds below 10%, as the accepted v3.0 low of 8.9%); exact replay: 0 mismatches.
- 0f.3 history-signal check (gain of history, v3.0 -> v3.1): supplier late share +2.5% -> **+5.6%**,
  delay +10.6% -> +9.0%, demand 4 weeks +2.5% -> **+3.8%**, late lots +0.1% -> **+2.8%**;
  cancellations −1.9% -> −0.3%. Customer memory is strong in the data (cancel share 23% with no
  recent short weeks -> 72% with 5–8), but the snapshot's open backlog already reflects recent
  shortfalls, so explicit history adds nothing there. Input added: `hist_fbias_l1..8` (actual /
  forecast per past week; items 91 -> 99 inputs).
- 0f.4 results on v3.1 (held-out seeds 3–7, 3 copies each, ensemble):

  | 6F operators | Floor | Model A | World (6F run) | 6G snapshot-only | 6G with history |
  |---|---|---|---|---|---|
  | Rationed allocation (units) | 14.11 | **8.26** | 10.00 | 9.59 | 10.44 |
  | Production (units) | 1.35 | 1.32 | 1.27 | **1.25** | 1.31 |
  | Yield (units) | 1.54 | 1.44 | **1.38** | **1.37** | 1.39 |
  | Late-order log loss | 0.654 | 0.657 | 0.663 | **0.635** | 0.648 |

  6G outlook: all 17 forecasts now beat the better of rule and constant (history version; raise and
  short-share only just). With vs without history: history better on lump, trim, reallocate and
  supplier delay; snapshot better on demand 4w, backlog cleared, attainment, line output; ties
  elsewhere — **the encoder still does not use the history the data now holds** (boosting gains
  +3–9% from it). G2: models beat the rule on follower weeks (0.72–0.73) but predict ~0.10–0.12
  late vs 0.144 actual, and 0.14–0.16 vs 0.285 in episode weeks: no anticipation. Boosting beats the
  encoder clearly on backlog cleared (0.12 vs 0.42, same MSE measure).
- **6G.6 Compact history inputs (approved 2026-11-23):** same data (v3.1), only the encoder's
  inputs change. The 8 raw weekly lags per measure (`hist_*`, ~70 columns per item) are replaced
  by a few computed summaries (`sum_*`): 4- and 13-week late share / delay / short share per
  supplier, weeks since its last late delivery; per item 4- and 13-week forecast bias, plan
  attainment, use and supply, short weeks, late-lot share, cancel / lump share, weeks since the last
  shortfall; per line 4- and 13-week utilisation, outage, overload share. Fewer inputs, the
  arithmetic done for the model (as the rationing layer). Retrain 6F + 6G together, with vs without
  history (3 copies); boosting check on the same summaries.
  - Built: `hgwm/encoder/history_summary.py` (`compact_history`), `--inputs compact` in
    `scripts/outlook_6g.py` and `scripts/history_signal_check.py compact`; 3 tests (values, no
    look-ahead). Items 99 -> 61 inputs, lines 33 -> 23.
  - Boosting on the summaries (history gain, raw lags -> summaries): demand +1.9/+3.8% -> +2.8/+4.2%,
    cancellations −0.3% -> **+6.2%**; but supplier late share +5.6% -> +1.7%, delay +9.0% -> +3.3%,
    late lots +2.8% -> −0.4% (the summaries lose the week-by-week supplier detail). So **suppliers
    keep their raw lags as well** (12 nodes, few inputs); items and lines use the summaries only.
  - **Result (3 copies, held-out seeds):** compact history beats raw-lag history on 12 of 17
    outlook forecasts (e.g. line output 0.573 -> 0.530, backlog cleared 0.450 -> 0.417,
    cancellations 0.667 -> 0.650), but **still does not beat the snapshot-only model**: history
    better on 7, snapshot better on 8, 2 ties, all within ~±0.03 except backlog cleared (snapshot
    0.353 vs 0.417). G2 unchanged (predicted 0.11–0.12 vs 0.144 actual). 6F operators: history
    rationed 9.79 / delay 0.681 vs snapshot 9.50 / 0.631 (the raw supplier lags hurt delays).
  - **Verdict:** at 3 seeds (~540 weeks) the encoder does not extract the modest history signal
    (+3–6% in boosting) beyond what the current state already carries.

## Phase 1 — L0 graph, schema, features `[x]` accepted on Phase 0 data

Acceptance checks, run on every seed (`artifacts/graph/seed_<k>/`; also automated in `tests/datagen/test_outputs.py`):
- [x] build runs on each `data/seed_<k>/` with no code change
- [x] node/edge counts and `bom_explode(A)` check still hold
- [x] reconciliation report is clean (no capacity/yield/pipeline differences)
- [x] dynamic features react to events: distance-to-binding = 0 exactly when a line is ≥ 90% utilized (8–27 weeks per seed); cover falls in 37/40 targeted demand spikes; supplier fill rate drops to 0.50–0.71 in shortage windows

Work items (code complete):
- 1.0 `data/loader.py` `[x]` — `load_dataset()` with column/reference/non-negative/uniqueness checks; ground truth loaded separately (never a feature).
- 1.1 `graph/schema.py` `[x]` — typed node/relation schema with validation.
- 1.2 `config/network.yaml` `[x]` — node/relation types (+ reverse relations), feature settings, horizon, transfer lead time.
- 1.3 `graph/build_graph.py` `[x]` — static graph from `mdm_*`; stable sorted indices; edges sorted by destination; BOM levels via Kahn (cycle → error); cross-check vs `gnn_edges.csv` (consistent).
- 1.4 `graph/features.py` `[x]` — static (tier depth, effective LT, single-source, explode totals, demand streams) + dynamic multi-hop (exploded requirement, demand exposure value, cover weeks, distance to binding line).
- 1.5 `graph/snapshots.py` `[x]` — per-week tensors x[T, N, F] per type, forward + reverse edges, save/load, `to_hetero_data()` (PyG).
- 1.6 `scripts/build_graph_data.py` `[x]` — writes `artifacts/graph/pilot/` (nodes, edges, panels, tensors, reconciliation, manifest).
- 1.7 Tests `[x]` — 37 pass, coverage 92% on pilot data (14 nodes / 19 edges; `bom_explode(A)` = {C:1, D:1, E:1, F:1, G:3}).
- PyTorch Geometric 2.8.1 installed in `E:\Conda\recon`; hetero-GNN smoke test runs on the output.

## Phase 2 — L0 data pipeline `[x]` — approved 2026-11-19 (recommended split, proportional allocation fallback accepted)

Goal: turn each seed into (a) supervised training examples for the world model,
(b) decision examples for the behavior prior, (c) the KPI layer. [DOC §4.2, §5.5, §9.1 item 5]

**Timing convention (applies to every task):** example *k* = state at the close of week
k−1 (= start of week k) + actions taken in week k + exogenous values of week k → what
was realised during week k + state at the close of week k. Weeks 2–260 → 259 examples
per seed. Nothing realised in week k may appear on the input side.

- **2.0 Small Phase 0 addition** `[x]` (done in 0b.5) — add a `started` column to `tx_allocation.csv`
  (units actually started after throughput loss). Today only good output is logged, so
  "realised production" and "yield" cannot be separated exactly (good = started × yield,
  rounded). Regenerate the 5 seeds; Phase 0/1 tests re-run.
- **2.1 ETL** `[x]` — `data/etl.py` + `data/orders.py`; reconciliation clean on all 5 seeds.
- **2.2 Feature roles** `[x]` — `data/feature_roles.py`: label every panel column as
  *state* (close-of-week stock, backlog, pipeline buckets, remaining capacity, trailing
  supplier stats), *exogenous* (demand, forecast, availability, OTIF, prices, freight,
  fuel), *static* (master data, BOM depth…) or *derived* (multi-hop). Test: every column
  has exactly one role — this is the leakage guard the triples builder uses.
- **2.3 Training triples** `[x]` — `data/triples.py`, one record per week covering the
  whole network:
  - inputs: state = graph tensors at week k−1; actions_k (production plan per made SKU,
    order qty per bought SKU, expedites per bought SKU); exogenous_k (node + global).
  - bookkeeping inputs (fixed, not learned): available = opening + arrivals in week k,
    capacity in week k.
  - operator labels (realised in week k):
    | Operator | Grain | Label | Source |
    |---|---|---|---|
    | allocation (rationing) | week × line × product | allocated qty (+ requested, limiting material) | `tx_allocation` |
    | realised production | week × made SKU | started units (≤ allocated) | `tx_allocation.started` (2.0) |
    | yield | week × made SKU | good / started | `tx_production`, `tx_yield` |
    | realised lead time | purchase order | weeks placed → received (+ expedited flag, weeks saved) | `tx_purchase_orders`, `tx_goods_receipts`, `tx_expedites` |
  - next-state targets: on hand, backlog, pipeline buckets at close of week k (for the state-level loss, DOC §5.1).
  - writes `artifacts/triples/seed_<k>/` (parquet per table + `index.json`).
- **2.4 Decision examples** `[x]` — `data/decisions.py`: (state at close of k−1 → actions
  in week k) per week, plus scale factors (weekly forecast volume) so a retrieved action
  can be rescaled to today's volumes, plus provenance (seed, week, fiscal week/date).
  Writes `artifacts/decisions/seed_<k>.parquet`. Feeds Phase 10.
- **2.5 Splits** `[x]` — `data/splits.py` + `config/splits.yaml`: temporal, never
  shuffled. Proposal: weeks 2–182 train / 183–221 validation / 222–260 test in every
  seed; rolling-origin folds inside train (train 1…k, test k+1…k+4); event windows
  tagged per split for reporting only (from the answer key; never a feature).
- **2.6 KPI layer** `[x]` — `kpi/` package (demand, inventory, production, supply, service, report), weekly + summarised by SKU / line / supplier
  and by fiscal quarter / year; works on the old pilot data too (extra files optional):
  - demand: forecast accuracy (1 − WMAPE), bias (Σforecast / Σactual), missed demand
  - inventory: weeks of cover, turns, weeks below safety stock, inventory value
    (on hand × unit cost), excess above target stock, stock-out weeks, backlog level and age
  - production: plan attainment (actual / plan), utilization (used / nominal), yield and
    scrap, bottleneck weeks (≥ 90%), plan-vs-actual gap by line
  - supply: fill rate (received / ordered), on-time %, in-full %, OTIF, lead-time
    attainment, PO cycle time, open-PO exposure (value), expedite count and cost
  - service: service level (shipped on time / demand), fill rate, backorder rate
- **2.7 Scripts** `[x]` — `scripts/build_training_data.py` (graph → triples → decisions →
  splits for every seed) and `scripts/compute_kpis.py` (KPI tables + short summary per seed).
- **2.8 Tests** `[x]` — `tests/data/`: timing/leakage (no week-k realised value on the
  input side), label consistency (allocated ≤ requested, started ≤ allocated, yield ≤ 1,
  lead time ≥ 1), triple count per seed, splits disjoint and ordered, KPIs equal
  hand-computed values on small fixtures, plan-vs-actual matches hand computation.
- **2.9 Validate + code review + tracker update** `[x]`

**Acceptance (guide + plan):**
- forecast accuracy ≈ 60% and bias (A < 1, B > 1) reproduced by the KPI layer (v2 data);
- OTIF dips in the unreliable windows (seed 0: S5 weeks 30–40, S4 130–140) and lead-time attainment drops in drift windows;
- utilization peaks (~0.94) and cover dips in visible (≥ +30%) unannounced spike windows;
- service KPIs reproduce `tx_backlog` (fill rate 93–98%, lost sales, lump releases at quarter ends);
- every seed yields 259 triples with all four operator labels populated and no leakage-test failures.

**Decisions (resolved 2026-11-19):** `started` added (0b.5); split 2–182 / 183–221 / 222–260 in
every seed, no hold-out seed; allocation may fall back to a proportional rule if it fails G2 (Phase 5).

**Results:**
- 184 tests pass (1 skipped), 97% coverage (KPI package 100%).
- Every seed: 259 examples (train 181 / validation 39 / test 39), 1,036 production labels
  (69–79 rationed line-product-weeks), 194–199 lead-time labels (3–5 censored at the end,
  11–19 expedited), decision table 259 × 67.
- Leakage test: garbling every week-k close-of-week value and every later week leaves the
  inputs of example k unchanged; bookkeeping closing stock = next-state on hand.
- KPI layer reproduces the generator: forecast accuracy 59–63%, bias A 0.92–1.00 / B 1.03–1.08,
  fill rate 91.7–97.1% (= `tx_backlog`), lumps only at quarter ends, excess 19–21% of SKU-weeks,
  supplier OTIF 70–83%. Seed 0: S5 OTIF dips in weeks 30–40; S4 OTIF 92% → 33% for orders
  placed in weeks 130–140 and 15% in the drift (150–185); Line1 utilization 0.81 vs 0.59 and
  finished-goods cover 1.4 vs 1.8 weeks in the unannounced +20% spike (180–184).
- KPI layer also runs on the old pilot data (lost sales / lumps reported as unknown).

**Changes beyond plan:**
- `po_id` appended to `tx_expedites` (generator) so expedites link to orders exactly; 5 seeds
  regenerated (numbers unchanged) and graph data rebuilt.
- `labels.py` (operator labels) and `periods.py` (fiscal periods; 52/13-week fallback) split out.
- Lead-time labels: `splits.censor_after(labels, last_week)` hides receipts after a split's
  end, so training never sees a lead time that was only known in validation.
- `build_training_data.py` refuses graph data built from different CSVs (stale check).

**Notes for later phases:**
- Exogenous inputs include `sup.availability` / `otif`, which are generator scenario parameters
  (real data will not have them). Phase 7 should also train the lead-time operator without them.
- In the generator, week-k purchase orders and expedites are decided after week-k receipts. They
  are still valid week-k actions, because nothing ordered in week k can arrive in week k.
- Finished goods sit below the planned safety stock in 53–58% of weeks in seed 0 (plan
  attainment A 86%, B 91%): capacity, rationing and throughput loss. This is a data
  characteristic and not a bug, but planners would read it as chronic under-coverage.

## Phase 4 — L2 fixed bookkeeping (conservation backbone) `[x]` — approved and accepted 2026-11-19 (all 4 decisions as recommended)

Build order: **Phase 4 first, then Phase 3.** The guide says the backbone comes before any
learning, and the two phases don't depend on each other.
[GUIDE Phase 4; DOC §4.4, Appendix B]

Goal: exact, parameter-free arithmetic that moves the real-unit state forward one week.
Learned operators (Phase 5) only emit quantities; these functions apply them. Every function
is pure: it returns a new state and never mutates its inputs. It never clamps to hide an
error: an impossible input (e.g. consuming more than is on hand) raises `BookkeepingError`.

Week order, matching the generator and Appendix B:
arrivals → availability → allocation → capacity bound → production → yield → consume →
WIP / dispatch of new orders → pipeline advance → ship & settle backlog.

- **4.1 Network tensors** `[x]` — `transition/network.py`: built once from `StaticGraph`:
  - BOM qty-per matrix Q[child, parent];
  - make / buy / finished masks;
  - line membership matrix (product × line);
  - make lead time + transfer for made components.

  Test: Q reproduces `bom_explode` from Phase 1 (A → C1 D1 E1 F1 G3).
- **4.2 State containers** `[x]` — `transition/state.py`. `WMState` holds real units only,
  as tensors with any leading batch dims `[..., N]` (ensemble × candidate plans for the
  planner):
  - `on_hand[N]`;
  - `pipeline[N, L]`: what will actually arrive in 1..L weeks (open POs + WIP);
  - `backlog`, held as aged buckets per fate so cancellations and lumps replay exactly
    (see decision 1):
    - `due_on_time[F, A]`;
    - `due_cancel[F, A]`, which cancels when its age reaches the SKU's patience;
    - `deferred_lump[F, R]`, keyed by weeks until the quarter-end release.

  Also: `WeekFlows` (receipts, started, good, consumed, shipped, cancelled, supplier
  short-shipped) and `WeekResult`.
- **4.3 Fixed operators** `[x]` — `transition/bookkeeping.py`:
  - `explode_bom(plan, Q)`: direct component requirement, level by level.
  - `explode_full(plan, Q)`: all levels (used by MRP / the planner).
  - `pipeline_advance(pipeline)`: arrivals = bucket 1; the rest shifts down a week.
  - `availability(on_hand, arrivals)`.
  - `proportional_allocation(requirement, available)`: the **approved fallback** for
    rationing and the G2 baseline. It shares a scarce component in proportion to each
    product's need.
  - `capacity_bound(plan, capacity, lines)`: proportional cut when a line's plan exceeds
    available capacity (same rule as the generator).
  - `feasible_production(alloc, on_hand, Q, capacity)`: the fixed upper bound
    `feasible_t(v)` that caps the production operator.
  - `consume(on_hand, started, Q)`: subtract started × qty-per; raises if stock would go
    negative.
  - `add_output(on_hand, pipeline, good, make_lt)`: finished goods go into stock now;
    components go into the WIP pipeline at their lead time.
  - `dispatch_orders(pipeline, qty, lead_time, fill_ratio)`: new POs go into their arrival
    bucket. Any shortfall is a logged `supplier_short` flow, so ordered = received + short +
    still open.
  - `settle_balance(on_hand, backlog, demand, fate_split)`, in the generator's order:
    1. due backlog ships first, oldest first;
    2. then this week's demand ships;
    3. the shortfall becomes a new lot with its fate;
    4. lumps are released at the quarter end;
    5. lots past their patience are cancelled.

    It returns shipped and cancelled quantities and the new backlog. With all shortfall
    marked "on_time" it reduces to the paper's B' = max(0, B + d − ship).
  - `check_conservation(before, flows, after)`: per-SKU residuals. Two balances must hold:
    - stock: opening + receipts + good − consumed − shipped = closing;
    - backlog: opening + demand − shipped − cancelled = closing.

    Zero residual is required.
  - `bookkeeping_step(state, decisions)`: composes the above, given the operator outputs
    (alloc, started, yield, lead times) as plain tensors.
- **4.4 Property tests** `[x]` — `tests/transition/test_bookkeeping.py` with hypothesis.
  Random valid states and flows, including batch dims, must satisfy:
  - stock and backlog conservation exactly;
  - no negative stock, and invalid inputs raise;
  - pipeline mass: before = arrivals + after;
  - proportional allocation never exceeds what is available or what is needed, and is
    proportional when scarce;
  - feasible production never exceeds capacity or material;
  - the backlog formula holds in the simple case;
  - batched results equal per-item results.
- **4.5 Replay test (exactness against the generator)** `[x]` —
  `tests/transition/test_replay.py`. Feed every seed's realised history through the
  bookkeeping for weeks 1–260:
  - **realised flows:** receipts at actual arrival week, `started` and good from
    `tx_allocation` / `tx_production`, WIP completions from `tx_production_orders`;
  - **demand and customer fates:** demand, and backlog fates from `tx_backlog`.

  Required: zero mismatches against
  - `tx_ledger` closing stock for all 7 SKUs;
  - consumption (= started × qty-per);
  - the `tx_backlog` columns shipped, cancelled, open_due and open_deferred.

  If the generator and the bookkeeping disagree anywhere, I report it and do not loosen the
  test.
- **4.6 Validate + review + tracker** `[x]`


**Results:**
- All 5 seeds replay **exactly** for 260 weeks: every stock, receipt, production, consumption and shipment value in `tx_ledger` matches, and so does every `tx_backlog` column (shipped from backlog, new backlog, lump released, cancelled, open due, open deferred, open total). There are zero mismatches.
- Negative controls:
  - a wrong customer patience shows up as mismatches;
  - a phantom arrival shows up as mismatches;
  - a lost arrival raises "consumption exceeds stock" (the bookkeeping refuses; it never clamps).
- Property tests (hypothesis): conservation of stock, pipeline and backlog for any valid inputs and any fate mix; allocation and the feasible bound never exceed materials, capacity or plan; the simple backlog formula B' = max(0, B + d − ship) holds; oldest lots ship first, lumps wait for their release, and patience 0 means the customer walks away; 8-week random rollouts stay non-negative; batched results equal item-by-item results; float32 runs.
- 215 tests pass (1 skipped), 97% coverage overall; `transition/` 96–100% per module.
- Files:
  - `transition/network.py`, `state.py`, `bookkeeping.py`, `backlog.py`, `week.py`, `replay.py`;
  - tests in `tests/transition/`.

**Changes beyond plan:**
- **Opening backlog file:** the generator now writes `tx_backlog_opening.csv`, the backlog lots open at the start of week 1, so the backlog can be replayed exactly from week 1. Seeds were regenerated and are otherwise byte-identical; graph and training data were rebuilt. The loader allows this file and `tx_expedites` to be empty.
- **Pipeline horizon:** the bookkeeping pipeline is 16 weeks by realised arrival week. This is separate from the 8 planner-view buckets used as features. The backlog tracks ages 0–59 weeks; older lots raise an error.
- **Conservation tolerance:** zero in float64; 0.01 unit in float32.

**Notes for Phase 6 (re-encoding):**
- **Planner-view pipeline:** the encoder features describe the pipeline as the planner sees it: ordered quantity by promised week, with overdue orders in bucket 1. The bookkeeping state holds the physical view: deliverable quantity by actual arrival week. Re-encoding therefore needs either order-level tracking or an approximation; to be decided in Phase 6.
- **Customer patience:** patience per SKU (A 0, B 2 weeks) and the quarter-end release weeks are customer and exogenous inputs. Phase 8 must supply them for planning scenarios.

**Acceptance:**
- All property tests pass: conservation, non-negativity and the backlog formula.
- Exact replay of all 5 seeds × 260 weeks (ledger, consumption, backlog).
- Functions run batched on CPU in float64 (exact) and float32 (training).

## Phase V — Network viewer (front end) `[x]` — approved and published 2026-11-20

Goal: pick a seed and a week and see the whole supply chain for that week at a glance:
forecast, demand, stock, production, purchase orders, arrivals, shipments and backlog.
Approved choices:
- **One build, two copies:** a private web link plus a repo copy that an export script refreshes.
- **Data:** all 5 seeds, with a seed picker.
- **Events:** planted events shown and labelled "scenario events".

Inserted before Phase 3 at your request.

- **V.1 Data export** `[x]` — `src/hgwm/ui/export.py` and `scripts/build_viewer.py`. For every seed
  it writes one compact JSON with:
  - **weeks:** date, fiscal year and quarter;
  - **per SKU and week:** forecast, demand, on hand, safety stock, weeks of cover, backlog (due /
    deferred), plan, started, good, receipts, consumed, shipped, open pipeline;
  - **per line and week:** installed and available capacity, used, utilization, stoppage label;
  - **per supplier and week:** orders placed, arrivals, late / short arrivals, quoted lead time,
    open-order value;
  - **flows per link and week:** supplier → part (receipts), part → product (consumption),
    pump → customers (shipped);
  - **weekly KPI tiles:** fill rate, backlog, inventory value, utilization, OTIF, forecast error;
  - **scenario events:** from `events_ground_truth`, shown only in the viewer, never fed to the model;
  - **the open orders of each week:** placed, promised, actual arrival, late flag, for the timeline.

  All values come from the existing tables and the Phase 2 KPI layer; nothing is recomputed
  differently. Size budget: under 4 MB for all 5 seeds.
- **V.2 Status rules + "what happened this week"** `[x]` — `src/hgwm/ui/status.py`, `narrative.py`.
  - **Status colours** are rule-based thresholds in one config:
    - **stock:** red = stock-out or new backlog; amber = below safety stock; green = healthy;
      blue = excess (above 1.5 × (safety stock + 1 week of use), the Phase 2 rule).
    - **line:** red = ≥ 98% used or a full stoppage; amber = ≥ 90% or partly stopped.
    - **supplier:** red = a late or short arrival this week; amber = orders overdue or a re-quote.
  - **Summary:** 3–4 plain sentences per week, chosen from the biggest deviations (demand vs
    forecast, shortfall, stoppage, late supplier, expedite, lump release).
- **V.3 Page** `[x]` — a single self-contained HTML page with SVG and plain JS (no build step):
  - **header:** seed picker, week slider (date and quarter), play / step buttons;
  - **event strip** under the slider: stoppages, spikes, supplier problems, fill-rate dips.
    Click a mark to jump to that week.
  - **KPI tiles:** 6 numbers, each with a change vs last week;
  - **network map:** suppliers → bought parts → Line 2 parts → Line 1 pumps → customers.
    - Each node is a card with its key numbers, a status colour and a text label. Colour is never
      the only signal.
    - Link thickness = units moved this week.
  - **"What happened this week" panel;**
  - **detail drawer** when you click a node: weeks −8 to +4 around the selected week, showing
    forecast vs actual, stock vs safety stock, plan vs actual, and an open-order timeline with
    late orders in red.
  - **Look and fit:** light and dark themes; works at laptop and phone width; keyboard ←/→ steps
    weeks.
- **V.4 Tests** `[x]` — `tests/ui/`:
  - export values equal the source tables for sample weeks;
  - every week of every seed is present and has no missing values;
  - flows balance: receipts / consumption / shipped equal `tx_ledger`;
  - status rules on hand-made cases;
  - narrative sentences quote the right numbers;
  - size budget.
- **V.5 Publish + check** `[x]`
  - Build the page with data embedded, publish it as a private web page (link to you), and keep
    the repo copy at `ui/network_viewer.html`.
  - Spot-check three known weeks of seed 0 against the CSVs:
    - Diwali shutdown, week 31;
    - S4 unreliable window, week 135;
    - unannounced +20% spike, week 182.

**Results:**
- **Where it lives:**
  - private web page: https://claude.ai/artifact/YRagRKy7A5U8ADw5iMxzy4
  - repo copy: `ui/network_viewer.html`, built from `ui/template.html` by `python scripts/build_viewer.py`.
- **Size:** 1.20 MB for all 5 seeds (budget 4 MB). A deep link such as `#s0-w182` opens a given seed and week.
- **Tests:** 12 tests in `tests/ui/`.
  - exported values equal `tx_ledger`, `tx_demand`, `tx_backlog` and `tx_capacity` for weeks 1, 31, 135, 182 and 260;
  - the map's flows equal ledger consumption and receipts in every week;
  - the event list equals the answer key;
  - status rules and weekly summaries are correct;
  - the build stays within the size budget.
- **Full suite:** 227 tests pass (1 skipped), 97% coverage; `hgwm/ui` 97–100%.
- **Spot checks (seed 0):**
  - week 31 reads "Line1 had 110 of 220 units of capacity (Diwali festival shutdown)";
  - week 135: A demand 128 vs forecast 82 (+56%), with S4's unreliable window active;
  - week 182 reads "A production was cut from 240 planned to 169 by a shortage of castings (C)".
- **Visual check:** one headless-browser screenshot. It led to a single fix pass:
  - the map now spans the full width, with the summary band above it;
  - capacity expansion is shown as a green tick, not a stoppage band;
  - truncated tile and card text fixed.

**Not done / limits:**
- **Converging edges:** edges into the pumps show their number on hover only, because 8 edges converge there and labels would collide.
- **Layout:** the layout is hand-placed for this 7-SKU network; other nodes fall back to stacked columns.

**Acceptance:**
- **Numbers:** any week of any seed shows every node with numbers that match the source tables.
- **Events:** the event strip matches `events_ground_truth`.
- **Usability:** the three spot-check weeks read correctly; the page works at phone width and in
  both themes.

**Later (not in this phase):** an overlay of world-model predictions vs actuals (after Phase 6)
and the planner's options (Phase 9).

## Phase 3 — L2 graph encoder `[x]` — approved 2026-11-19, accepted 2026-11-20
[GUIDE Phase 3; DOC §4.3]

Goal: z(v), one latent vector per node, from the state at the close of week k−1.
The encoder has no loss of its own; Phases 5–7 train it through the operators.

- **3.1 Encoder inputs** `[x]` — `encoder/inputs.py`:
  - **What goes in:** each example's state is graph tensors at week k−1 (all node feature
    columns). Global features (prices, freight, fuel) are broadcast to every node.
  - **What stays out:** week-k exogenous values go to the operators, not the encoder
    (Appendix B: `z = encoder(s)`); see decision 4.
  - **Re-encoding contract:** each input column is tagged with how it is rebuilt during a
    rollout:
    - *static* (master data);
    - *state* (read from `WMState`);
    - *rollout-derived* (recomputed from the WM state plus the last week's flows plus a
      4-week memory, e.g. utilization, trailing OTIF, cover, distance to binding).

    Test: every column has a tag. The recompute function itself and its check that it
    matches history are built in Phase 6, where re-encoding happens.
- **3.2 Feature scaling** `[x]` — `encoder/normalize.py`:
  - signed log1p for quantities (stock levels go from 0 to 4,000; unit cost to 7,000),
    then standardise;
  - flags and fractions left unscaled;
  - **fitted on train weeks only** (leakage), saved as JSON and reloadable.
- **3.3 Dataset** `[x]` — `encoder/dataset.py`: Phase 2 example weeks → scaled PyG
  `HeteroData` (one graph per example week), filtered by split, batched with the PyG
  DataLoader.
- **3.4 Encoder** `[x]` — `encoder/gnn.py`:
  - **Input:** per-type input projection (types have 28 / 8 / 11 / 3 features) to hidden
    dim 32.
  - **Layers:** 2 R-GCN layers implementing exactly
    h' = σ(W₀h + Σ_r mean_{u∈N_r(v)} W_r h_u) over all 8 relations (forward + reverse),
    with ReLU, LayerNorm and dropout 0.1.
  - **Output:** per-type `z [N_t, 32]`.
  - **Options:** HGT behind a config switch (`kind: rgcn | hgt`); edge weights (qty-per)
    off by default.
  - **Config:** `config/model.yaml` (`encoder:` section).
- **3.5 Tests** `[x]` — `tests/encoder/`:
  - output shapes for one week and for a batch of 32 weeks;
  - gradients reach every parameter from a dummy loss;
  - relabelling nodes permutes outputs the same way (equivariance);
  - same seed gives the same output;
  - the scaler sees only train weeks;
  - HGT variant shapes;
  - **learning-signal smoke test:** a linear head on z, trained 200 steps to predict
    next-week on hand (seed 0 train weeks), cuts its loss by ≥ 50%. This only shows that
    gradients carry signal; it is not a quality claim.
- **3.6 Validate + review + tracker** `[x]` — includes the parameter count (≈ 28k at
  32 dims: input projections ~2k + 2 layers × (8 relation + 4 root matrices of 32×32)).

**Results:**
- **Files:**
  - `src/hgwm/encoder/` with `config.py`, `inputs.py`, `normalize.py`, `dataset.py` and `gnn.py`;
  - `config/model.yaml`;
  - tests in `tests/encoder/` (14 tests).
- **Inputs:** every column of the state at k−1, with prices / freight / fuel broadcast to each node.
  Each column carries a rebuild tag for Phase 6 re-encoding: ns 11 state, 9 static, 5 rollout,
  2 scenario, 1 policy (safety stock); res, sup, dem and global are tagged likewise.
- **Scaling:** fitted on weeks 1–181 only (the inputs of the train examples 2–182). A test garbles
  every later week and the fitted scales do not change. Flags are left as they are; quantities get
  signed log1p and are then standardised; fractions are standardised.
- **R-GCN:** 2 layers, 32-dim output, **31,840 parameters**. That is more than the 28k I estimated
  because of the per-type input projections, output heads and LayerNorms. HGT has 57,224.
- **Checks passed:**
  - output `[N_type, 32]` for one week and for a batch of 32 weeks;
  - gradients reach every parameter;
  - relabelling nodes permutes the output the same way;
  - the same seed gives the same output;
  - bad inputs raise.
- **HGT:** its attention prior gets no gradient for `supplied_by`, because each supplier has one
  incoming edge and a softmax over one neighbour is constant. This is documented in the test; the
  default R-GCN has no such gap.
- **Learning-signal smoke test (seed 0):** z + a linear head predicting next week's on hand.
  - Train MSE falls from 1.01 to 0.065 in 200 steps, so the acceptance check passes.
  - **Validation shows overfitting:** MSE was 0.59 at step 50, better than the persistence baseline
    of 0.71, but 0.77 at step 200.
  - Expected for one seed and no regularisation. Phase 7 handles it with all 5 seeds, early
    stopping on validation, weight decay and the latent-size comparison (7.3).
- **Full suite:** 263 tests pass (1 skipped), 97% coverage; the encoder package is 97–100%.

**Acceptance:**
- Forward pass yields `[num_nodes, latent_dim]` per type.
- Gradients flow from a dummy downstream loss.
- The scaler is fitted on train weeks only.
- The smoke test passes on seed 0.

**Decisions for you (Phases 3 + 4):**
1. **Customer backlog behaviour is an exogenous input, not a 5th learned operator**
   *(recommended)*. Whether a shortfall ships on time, waits for a quarter-end lump or is
   cancelled is the customer's decision. It enters as a seasonal fate mix:
   - history uses the actual fates;
   - planning scenarios draw them in Phase 8.

   This follows the paper's operator rule (endogenous vs exogenous).
2. **Bookkeeping in PyTorch, batched** *(recommended)*:
   - **Why:** the same code then serves replay tests, multi-step training (Phase 7) and the
     planner's 80 candidates × 5 ensemble members × 8 weeks (Phase 9).
   - **Alternative:** NumPy is simpler, but it would need rewriting later.
3. **Encoder: R-GCN, 2 layers, 32-dim latent** *(recommended; the white paper also uses 2 / 32 for the
   pilot)*. Training data is 905 graphs of 14 nodes (181 train weeks × 5 seeds). The latent size is a
   config value; Phase 7 compares 16 / 32 / 64 and HGT on validation.
4. **Encoder sees the state only (close of k−1)** *(recommended, as in Appendix B)*:
   - **Why:** week-k demand, capacity and prices go straight to the operators.
   - **Alternative:** feeding them to the encoder too is possible, but blurs "state" vs
     "scenario".

## Phase 5 — L2 learned operators `[x]` — approved and accepted 2026-11-20
[GUIDE Phase 5; DOC §4.4, §5.4, Appendix B]

Goal: the four learned operators, each turning (node encoding or simple features, the week's
action, the week's exogenous values) into real units. Physical limits are guaranteed by
construction, never by hoping the model learns them.

**Design (applies to all four):**
- **Scale-free targets** (Phase 3 diagnostic, 7.4) predict a ratio; fixed arithmetic turns it into
  units:

  | Operator | Grain | Target (ratio) | Units out | Guarantee |
  |---|---|---|---|---|
  | allocation | week × line × made product | granted share g = allocated / plan ∈ [0, 1] | alloc = project(g × plan) | fixed projection to capacity and materials: never uses more than is there |
  | realised production | week × made product | throughput r = started / allocated ∈ [0, 1] | started = r × alloc | started ≤ alloc ≤ feasible_t(v) |
  | yield | week × made product | y = good / started ∈ [0, 1] | good = y × started | good ≤ started |
  | lead time | purchase order at placement | delay d = lead time before any expedite − quote; fill f = received / ordered ∈ [0, 1] | LT = max(1, round(quote + d)), qty = f × ordered | LT ≥ 1, received ≤ ordered |

- **Two interchangeable variants, the paper's order (§5.4):**
  - **Trees first:** gradient-boosted trees on simple features plus, optionally, a frozen z.
    Backend: scikit-learn HistGradientBoosting (LightGBM-style), with LightGBM used if installed.
    Outputs are clipped to range.
  - **MLP heads second:** they read z from the encoder and are trained jointly with it in Phase 7.
    Outputs are bounded by sigmoid / softplus.
- **Inputs are built from quantities the weekly step has in hand** (plan, availability = on hand +
  arrivals, capacity incl. overtime, quotes, supplier exogenous values, prices), so the same feature
  code serves history now and rollouts in Phase 6. Nothing realised in week k is used. The expedite
  decision comes after placement, so it is not a lead-time feature: the operator predicts the lead
  time before any expedite, and the fixed `expedite` applies the −1 week.

**Tasks:**
- **5.1 Feature builders** `[x]` — `operators/features.py`: one function per operator, from step
  quantities to a feature matrix with named columns. A history adapter builds the same matrices from
  the Phase 2 triples plus graph tensors.
- **5.2 Fixed projection** `[x]` — `transition/bookkeeping.py`: `project_allocation(alloc_raw,
  available, capacity)` = capacity bound, then proportional material projection. It guarantees
  feasibility whatever the operator outputs.
- **5.3 Tree operators** `[x]` — `operators/trees.py`: `TreeOperator` (fit / predict / save / load,
  seed and bootstrap ready for the M=5 ensembles in Phase 6), plus target transforms and clipping.
- **5.4 MLP operators** `[x]` — `operators/heads.py`: `FractionHead` (sigmoid), `LeadTimeHead`
  (1 + softplus for the lead time, sigmoid for fill). `OperatorSet` holds the four MLP heads over
  z + features and returns units.
- **5.5 Operator step glue** `[x]` — `operators/apply.py`: `run_production_chain(...)` and `run_lead_time(...)` run allocation →
  production → yield in the Appendix B order, with a fixed proportional rule available as a
  drop-in. It returns started, good and alloc for `WeekInputs`.
- **5.6 Tests** `[x]`
  - Ranges, production ≤ feasible and yield ∈ [0, 1], each for any raw output (hypothesis).
  - The projection never exceeds material or capacity.
  - Feature builders use start-known inputs only: a leakage test garbles week-k realised values.
  - Trees fit and predict; MLP gradients flow; save / load round-trip.
- **5.7 Sanity fit** `[x]` — `scripts/fit_operators.py`: fit the trees on the train weeks of all
  5 seeds and report validation error against fixed baselines:

  | Operator | Baseline |
  |---|---|
  | allocation | the proportional rule (gate G2 evidence) |
  | production | the mean throughput |
  | yield | the per-SKU mean |
  | lead time | the quote (delay 0) |
  | fill | 1 |

  A report, not a gate: proper training and gates are Phases 7 and 11.
- **5.8 Validate + review + tracker** `[x]`

**Results:**
- **Files:** `src/hgwm/operators/` (`features.py`, `history.py`, `trees.py`, `heads.py`, `apply.py`),
  `transition/bookkeeping.project_allocation`, `scripts/fit_operators.py`, and 9 tests in
  `tests/operators/`. Full suite: 272 tests pass (1 skipped), 97% coverage; operators package 95–100%.
- **Acceptance:** an "operator" that returns random out-of-range numbers still yields an allocation
  within materials and capacity, started ≤ allocation (= feasible), good ≤ started, all shares in
  [0, 1], lead time a whole number of weeks ≥ 1, and fill in [0, 1]. Tested with hypothesis, batched,
  in whole units too. With no operator the chain is exactly the proportional rule (the approved
  fallback).
- **Leakage:** garbling every realised label leaves all feature columns unchanged.
- **MLP heads:** gradients reach the node encoding through the whole chain, so they train jointly
  with the encoder in Phase 7.
- **Sanity fit:** trees fitted on train weeks of all 5 seeds; validation weeks 183–221; errors in
  real units:

  | Operator | Trees | Fixed baseline | Reading |
  |---|---|---|---|
  | Allocation, all rows | 0.97 | proportional 1.92 | learned rationing halves the error |
  | Allocation, rationed rows (106) | 6.94 | proportional 13.81 | (captures B's priority) |
  | Production (started) | 1.39 | mean throughput 2.52 | congestion is learned |
  | Yield (good) | 1.75 | per-SKU mean 1.75 | **no gain**: keep yield constant (paper §5.4) |
  | Lead time | 0.150 wk, 88% exact | quote 0.150 wk, 88% exact | **ties**: the point estimate is the quote |
  | Fill (units received) | 9.8 | "delivers in full" 11.5 | small gain, bias 1.01 |

**Findings and changes:**
- **Absolute-error loss is the default.** With squared error the lead-time trees were 3.5× worse
  than the quote (0.53 wk) and fill was 5× worse (55.5 units). The targets pile up at delay 0 /
  fill 1, so the mean rounds the wrong way. The median fixes it.
- **Lead time needs a distribution, not a point.** Validation orders are 88% exactly on the quote;
  the useful signal is the risk of being late (23% of train orders, 12% of validation orders). In
  Phase 6/7, model a probability of delay (quantiles or a classifier over −1/0/+1/+2 weeks), with
  ensembles. Validation is calmer than train, so a point estimate cannot show the gain.
- **G2 evidence so far:** a learned allocation is worth keeping, and yield should stay constant.
- **Backend:** LightGBM is not installed; scikit-learn's HistGradientBoosting is used and LightGBM
  is picked up automatically if installed.

**Acceptance (guide):** outputs respect ranges; production ≤ feasible; yield ∈ [0, 1]. They must hold
for any input and any raw model output.
**Decision carried forward:** allocation stays proportional and yield constant if they fail gate G2
(paper §5.4); 5.7 gives the first evidence.

## Phase 5R — Operators: MLP only, no trees `[x]` — approved and done 2026-11-20

**Why:** a tree passes no gradient, so with tree operators the encoder cannot be trained through
them and z never learns what the operators need. The paper and guide allowed trees "at pilot
scale"; we drop them in favour of the end-to-end path. All operators become MLP heads over
z (encoder) + step features, trained jointly with the encoder by backprop. Ensembles (M = 5) become
five independently initialised networks (different seed and data order), not bagged trees.

**Unchanged:** the feature builders, the fixed projection, `run_production_chain` /
`run_lead_time`, the range guarantees, the leakage test and the proportional fallback.

**Tasks:**
- **5R.0 More histories** `[x]` — seeds 5–19 generated (`gen_synthetic.py --first-seed 5 --seeds 15`),
  built through graph / triples / KPIs; seed 0 regenerates byte-identically. `num_seeds: 20` in
  `data_gen.yaml`; the viewer keeps seeds 0–4 (size budget).
- **5R.0b Compact encoder** `[x]` — `EncoderConfig.num_bases` (basis sharing), `shared_root`,
  `output_layer`; `encoder.config.compact()`. Weights: full 32-d 31,840 · compact 32-d 9,024 ·
  full 16-d 8,752 · compact 16-d 2,992.
- **5R.1 Remove trees** `[x]` — delete `operators/trees.py`, its tests, `artifacts/operators/trees/` and the
  tree wording in docstrings. Move `lead_time_from_delay` to `operators/apply.py`. Log the
  deviation from the guide's "LightGBM at pilot scale" under Open decisions.
- **5R.2 Lead time as a distribution** `[x]` — `LeadTimeHead` outputs probabilities over delay classes
  {≤ −1, 0, +1, +2, ≥ +3} weeks vs the quote (softmax). This replaces 1 + softplus; train data:
  −1: 24, 0: 497, +1: 85, +2: 31, +3: 6. Point lead time = the most likely class; P(late) is
  reported. Fill keeps its own sigmoid output.
- **5R.3 Joint training** `[x]` — `operators/train.py`: for each (seed, week), encode the close-of-(k−1)
  state graph with the Phase 3 R-GCN (32-d), take z for made / bought products, run the heads.
  - Losses: absolute error on each ratio, weighted by the row's quantity (plan / allocated / started
    / ordered), so errors count in real units (the Phase 5 finding: median, not mean). Lead-time
    delay: cross-entropy.
  - Adam with weight decay, dropout 0.3, early stop on validation loss; train weeks of all 20 seeds
    (7.4 controls). Saved as `state_dict` (no pickles).
- **5R.4 Sanity fit rerun** `[x]` — `scripts/fit_operators.py` uses the MLP. Same validation weeks and
  baselines as 5.7, with the tree numbers kept as a reference column, plus a **features-only**
  ablation (z set to zero) to show whether the trained encoder adds anything.
- **5R.5 Ensemble ready** `[x]` — `train(seed=…)` makes independent members; a quick 5-member run reports
  the spread on validation (full ensemble wiring stays in Phase 6).
- **5R.6 Tests**
  - Gradients reach the encoder's **parameters** (not only z) through the full chain on a real state
    graph.
  - The delay probabilities sum to 1, and the lead time is a whole number of weeks ≥ 1.
  - A tiny training run lowers the loss.
  - A `state_dict` round-trip gives identical outputs.
  - The range, feasibility and leakage tests from 5.6 are kept.
- **5R.7 Validate + review + tracker** `[x]` — full suite, ruff, coverage ≥ 80%, and Phase 5 / 5R results
  here.

**Results** (validation weeks 183–221; errors in real units; 1.0 = baseline in relative loss):
- **Files:** `operators/heads.py` (AllocationHead, categorical LeadTimeHead, delay helpers),
  `operators/model.py` (encoder + heads; state_dict + JSON, no pickles), `operators/train.py`,
  `operators/evaluate.py`, `encoder/dataset.GraphBank` (dense batching, tested equal to one graph at a
  time), `scripts/fit_operators.py` (`--variants`, `--quick`, `--reuse`); `operators/trees.py` deleted.
  Suite: 280 pass (1 skipped), coverage 98%.
- **Allocation head = proportional rule + learned bounded correction**, zero-initialised, so an untrained
  head is exactly the approved fallback (tested).
- **Variants** (one model each, seed 0; 13,546 allocation / 2,548 order train rows):

  | Variant | Encoder weights | Alloc. | Prod. | Yield | Delay | Fill | Total |
  |---|---|---|---|---|---|---|---|
  | full-32 | 31,840 | 0.59 | 0.82 | 0.81 | 0.92 | 0.54 | 3.68 |
  | compact-32 | 9,024 | 0.56 | 0.73 | 0.81 | 0.87 | 0.55 | 3.51 |
  | full-16 | 8,752 | 0.56 | 0.84 | 0.81 | 0.81 | 0.55 | 3.58 |
  | **compact-16** | **2,992** | 0.56 | 0.71 | 0.81 | 0.86 | 0.55 | **3.48** (best) |
  | features-only (z = 0) | 0 | 0.55 | 0.73 | 0.81 | 0.84 | 0.55 | 3.49 |

- **Ensemble** (compact-16, 5 members, all 20 seeds' validation weeks), in units:

  | Operator | Ensemble | Baseline | Trees (5 seeds, ref.) |
  |---|---|---|---|
  | Allocation, all rows | 0.68 | proportional 1.62 | — |
  | Allocation, rationed rows (375) | 5.48 | proportional 13.16 | — |
  | Production (started) | 1.68 | mean throughput 2.48 | — |
  | Yield (good) | 1.72 | per-SKU mean 1.73 | — |
  | Lead time, most likely week | 0.202 wk, 84% exact | quote 0.198 wk, 84% exact | — |
  | P(late): Brier / log loss / AUC | 0.105 / 0.605 / 0.65 | train rate 0.113 / prior 0.622 | — |
  | Fill (units received) | 16.9 | "delivers in full" 32.4 | — |

  Spread between members: allocation 0.19 units on average (95th percentile 1.18), P(late) 4 points.
- **Same rows as the trees (seeds 0–4 validation; compact-16 single model vs trees):** allocation 0.79
  vs 0.96 (rationed 5.68 vs 6.94) — MLP better; production 1.65 vs 1.39 — trees better; yield 1.74 vs
  1.75 — no gain for either; fill 9.7 vs 9.8 — equal; lead time 0.181 vs 0.150 wk — the MLP's most
  likely week is slightly worse than the quote.

**Findings:**
- **Smaller is better:** the 2,992-weight compact-16 encoder beats the 31,840-weight default. Phase 7.3
  starts from compact-16.
- **The encoder adds nothing yet at one step:** features-only (no encoder) scores 3.49 vs 3.48. On a
  7-item network the step features carry the one-week signal. Phase 6/7 must show the encoder's value in
  multi-week rollouts (state carried forward) or drop it; tracked as a Phase 7 check.
- **Lead time is the weak operator.** P(late) has some signal (AUC 0.65; Brier and log loss slightly
  better than the baselines) but over-predicts lateness (16% predicted vs 13% actual): validation weeks
  are calmer than training (train orders 23% late). The point week does not beat the quote. Use the
  distribution (sampling) in rollouts, never the point; recalibrate in Phase 7.
- **Ensembles help:** the 5-member mean beats every single member on allocation (0.68 vs 0.71–0.76 units).
- **Yield:** no gain over the per-SKU mean for any model: keep yield constant (G2, paper §5.4).
- **5R.8 Experiments** `[x]` (2026-11-20, `scripts/compare_operators.py` → `compare_report.json`): compact-16
  vs features-only, trained on 5 vs 20 histories, 5 copies each, all scored on the same validation rows
  (test weeks untouched). Allocation error in units (member mean ± std), all validation rows
  (baseline 1.62):

  | | 20 histories | 5 histories |
  |---|---|---|
  | compact-16 (encoder) | 0.695 ± 0.026 | 0.883 ± 0.018 |
  | features-only | 0.722 ± 0.013 | 0.814 ± 0.025 |

  - **20 vs 5 histories:** 20 is better even on the original 5 histories' own validation weeks
    (allocation 0.73 vs 0.92; production 1.78 vs 2.15 units). Overall: allocation −21%, production −17%
    (encoder); −11% / −10% (features-only). Yield, fill and lead time barely change. 5 histories already
    beat every baseline and roughly match the trees (0.92 vs 0.96 on seeds 0–4), so more examples of the same
    patterns improve accuracy, but are not required to learn them.
  - **Encoder:** with 20 histories it gives a small, consistent allocation gain: −4% overall, −5% on unseen
    histories (0.685 vs 0.719), −3% in disruption weeks. In disruption weeks it ranks late orders better
    (AUC 0.66 vs 0.62). It ties on production, yield and fill. With 5 histories it hurts: allocation
    0.88 vs 0.81, production 2.06 vs 1.89, and unstable lead time. The encoder needs data; it overfits
    with less. This corrects the single-model reading above (3.48 vs 3.49 hid the allocation gain).
  - Caveat: 2 of the 5 features-only copies on 5 histories stopped at the 200-epoch cap (best epochs 197,
    199), so that cell may be slightly under-trained.

**Acceptance:**
- The guide's criteria still hold for any output.
- There are no tree models in the code.
- The encoder trains through the operators (gradient test).
- The sanity fit reports MLP vs baselines vs trees (reference) vs features-only.

**Risk:** the data is small (3,393 train rows; 643 train orders; about 100 rationed rows in
validation), and a small MLP may not match the trees' allocation error of 6.94 on rationed rows.
If it doesn't, we report that honestly; the G2 fallback (proportional allocation, constant yield)
still applies.
**Relation to Phase 7:** this pulls forward the one-step supervised operator training. Phase 7 keeps
the multi-step rollout training, the nominal / persistence baselines and the encoder size check.

## Phase 6 — L2 world-model step, re-encoding, rollouts, ensembles `[x]` — approved (D1–D6 as recommended) and accepted 2026-11-20
[GUIDE Phase 6; DOC §4.3–4.5, Appendix B]

Goal: start from the actual state at the close of any week t and roll the world model forward H weeks
(1–8). Each week: encode the current state → operators → exact bookkeeping → predicted state, which is
re-encoded for the next week. Run it as an ensemble (5 copies × sampled supplier delays) to give a
mean and a band, and back-test it on history.

**What goes in each week:**

| Input | Phase 6 source (back-test) | Later source |
|---|---|---|
| State (stock, backlog, orders in transit) | the predicted state from the previous week (the actual state in week 1) | same |
| Actions (production plan, purchase orders, expedites) | a fixed schedule: the actual decisions, or the Supply POR | Phase 9 planner candidates; Phase 10 behaviour prior |
| Exogenous (demand, forecast, capacity incl. overtime / outages, supplier availability / OTIF / quotes, prices, freight) | the actual history of those weeks | Phase 8 generators |
| Customer behaviour on shortfalls (wait / cancel / lump, patience) | the actual history | the historical mix per SKU (decision D4) |

**Decisions to approve (recommendation first):**
- **D1 Pipeline view:** keep an order book in the rollout state (each open purchase order: quantity,
  promised week, predicted arrival week). The encoder sees the planner's view (by promised week, overdue
  orders in bucket 1); bookkeeping uses the physical view (by predicted arrival). Alternative: approximate
  the planner's view from the physical buckets (simpler, inexact).
- **D2 Future inputs:** Phase 6 uses actual history for exogenous values and customer behaviour
  (back-test). Forward use waits for Phase 8.
- **D3 Actions:** a fixed schedule (actual decisions or POR) plus a policy hook `policy(state, week) →
  actions` for later phases. A closed-loop "business as usual" rule policy (porting the generator's MRP)
  is deferred to Phase 7.2, where the nominal simulator is built anyway.
- **D4 Customer behaviour forward:** the historical wait / cancel / lump mix and patience per SKU, as
  fixed inputs. A learned customer operator stays in Phase 13.
- **D5 Uncertainty:** 5 ensemble copies × 20 delay samples = 100 paths; report mean, P10, P50 and P90.
- **D6 Yield:** constant per-SKU mean yield (Phase 5R: the learned head never beats it); allocation,
  production, lead time and fill are learned. Each operator stays switchable to its fixed fallback.

**Tasks:**
- **6.1 Rollout state** `[x]` — `transition/rollout_state.py`: `RolloutState` = `WMState` + order book (D1)
  + a 4-week memory (receipts, lateness and fill per supplier; last week's capacity used and yield).
  `state_at(history, week)` builds the actual state at the close of any week from the history tables.
- **6.2 Re-encoding** `[x]` — `encoder/rebuild.py`: rebuild every encoder input (ns 28, res 9, sup 11, dem 3,
  global 4 columns) from the rollout state + exogenous inputs + master data + policy, following the
  Phase 3 rebuild tags (static / state / scenario / policy / rollout). Then scale it and hand it to the
  encoder.
  - **Check:** on actual history (real states), the rebuilt features equal the ETL graph tensors, column
    by column, for every week and seed; any column that cannot match exactly is listed with its
    tolerance and reason.
- **6.3 Week inputs** `[x]` — `transition/inputs.py`: `ExogenousPath` (H weeks of demand, capacity, supplier
  conditions, prices, customer behaviour) and `ActionSchedule` (H weeks of plan, orders and expedites),
  both buildable from history or the POR; the `Policy` protocol (D3).
- **6.4 World-model step** `[x]` — `transition/step.py` (Appendix B order), one pure, batched function:
  1. encode the state → z;
  2. this week's arrivals → available material;
  3. allocation → fixed projection (capacity, materials);
  4. production started;
  5. yield (D6);
  6. lead time + fill for new orders, with the delay sampled from the probabilities;
  7. `bookkeeping_step` (conservation checked);
  8. update the order book and memory → next state.
- **6.5 Rollout + ensemble** `[x]` — `transition/rollout.py`: H weeks for M copies × S samples, batched; returns
  every week's state and flows plus the mean / P10 / P50 / P90 summary. Saved models load from
  `artifacts/operators/mlp/compact-16/`.
- **6.6 Back-test** `[x]` — `scripts/backtest_rollout.py`: start weeks 183–213 of all 20 seeds (validation
  only; test untouched), horizons 1 / 4 / 8, actual actions and exogenous values. Compare predicted vs
  actual stock, production, receipts, shipments, backlog and fill rate, in units and %. Compared against:
  - the **fixed-rule model** (proportional allocation, full throughput, constant yield, quote lead
    time, full fill) through the same bookkeeping;
  - the **features-only** model (no encoder): the first 4- and 8-week evidence for 7.5.
  - Plus **band coverage**: how often the actual value falls inside P10–P90 (target about 80%).
- **6.7 Tests**
  - **Oracle:** operators that return the actual ratios and delays reproduce history exactly over
    8 weeks (rollout = history).
  - **Garbage operators:** random outputs still give non-negative, conserved states every week.
  - Rebuild = ETL on history (6.2).
  - Batched = one-by-one; same random seed → same paths.
  - Ensemble spread is 0 when all copies are identical.
- **6.8 Validate + review + tracker** `[x]` — full suite, coverage ≥ 80%, results here.

**Results:**
- **Files:**
  - `transition/rollout_state.py`: `OrderBook`, `RolloutState`, trailing supplier stats.
  - `transition/inputs.py`: `WeekExogenous`, `WeekActions`, `ActionSchedule` (from history or the
    POR), `Policy`.
  - `encoder/rebuild.py`: `RebuildContext`, `rebuild_features`.
  - `transition/week_operators.py`: model / rule / oracle operators.
  - `transition/step.py`, `transition/rollout.py`, `transition/history.py` (`HistoryWorld.state_at(week,
    known_only)`).
  - `scripts/backtest_rollout.py`.
  - Also: `FeatureScaler.transform_torch`, `encoder.dataset.stack_graphs`.
  - 12 new tests; suite 293 pass (1 skipped), coverage 98% (new modules 91–100%).
- **Re-encoding is exact:** on all 260 weeks of seed 0, every one of the 55 encoder inputs rebuilt from
  the rollout state equals the ETL graph tensors, and the order book's physical view equals the
  bookkeeping pipeline.
- **Oracle rollouts reproduce history:** fed the actual outcomes, 8-week rollouts from weeks 20, 150 and
  240 give stock, pipeline and backlog identical to history, and identical encoder inputs every week.
- **Any operator output stays physical:** random operator weights + random plans and orders over 8 weeks
  give non-negative, conserved states (checked inside the bookkeeping every week), and the book always
  matches the pipeline.
- **Speed:** a 100-path (5 members × 20 samples) 8-week ensemble rollout takes about 1 s on CPU.
- **Start state = what was known (added during the back-test):** `state_at(t, known_only=True)` expects
  open orders on their promised week (overdue: next week), in full, and open lots on their planned
  completion. The first back-test run started from the replay state, which already holds when open orders
  WILL arrive; that leaked future delays and made the fixed rules look perfect on receipts.
- **Back-test** (20 seeds × start weeks 183–213 × 8 weeks, actual decisions and exogenous values; error of
  the median path in % of the actual):

  | Quantity | Week 1 | Week 4 | Week 8 (encoder / features-only / rule) |
  |---|---|---|---|
  | Stock on hand | 10.4% | 12.6% (rule 14.6%) | **16.2% / 16.0% / 21.0%** |
  | Production started | 4.5% | 4.3% (rule 5.9%) | **4.6% / 4.6% / 6.3%** |
  | Backlog (avg 7 units) | 10.7% | 22.5% (rule 25.8%) | 37% / 38% / 43% |
  | In transit | 9.9% | 7.9% (rule 8.7%) | 7.6% / 7.3% / 8.8% |
  | Receipts | 31% | 36% (rule 37%) | 35.5% / 35.0% / 37.0% |
  | Cumulative shipments | 1.2% | 0.9% (rule 1.0%) | 0.9% / 0.9% / 1.0% |

  Band coverage (actual inside P10–P90, target 80%): stock 16–27%, production 17–24%, in transit 55%,
  receipts 58–86%, backlog and shipments 85–95% (mostly near-certain values).

**Findings:**
- **The learned operators carry over to multi-week rollouts:** after 8 weeks, stock error is 23% lower and
  production error 27% lower than with the fixed rules.
- **The encoder still adds nothing at 4 or 8 weeks:** features-only ties or slightly beats it (stock 16.0%
  vs 16.2% at 8 weeks). 7.5 evidence: the encoder has not yet earned its place; Phase 7's rollout training
  is its last chance on this pilot.
- **Receipts are the biggest error (31–37%) and no model improves them:** the timing of orders already
  open at the start is unknown, and the lead-time operator cannot predict which orders run late
  (Phase 5R). This also drives most of the week-1 stock error (10%).
- **The bands are far too narrow** (stock 16–27% coverage vs 80% target): only supplier delays are
  sampled; production, yield and fill are point predictions, and the 5 members agree closely. → 7.6.


**Acceptance:**
- (Guide) An 8-week rollout stays non-negative and conserved every week; the ensemble returns a mean and
  a spread.
- (Added) Rebuilt features match history.
- (Added) The oracle rollout reproduces history.
- (Added) The back-test report exists for horizons 1 / 4 / 8 against the fixed-rule and features-only
  models, with band coverage.

**Not in this phase:** training on rollouts (7.1), the closed-loop rule policy (7.2), exogenous generators
(8), the planner (9), the behaviour prior (10).
**Risk:** a few rollout-derived features (trailing supplier stats, cover, distance to binding) may not
be exactly reproducible from the rollout state; 6.2 will list any gap before the back-test relies on it.

## Phase 6E — Does the encoder earn its place? Tests A–E `[x]` — approved 2026-11-20 (DA1, DA2, DC1, DR as recommended), E approved 2026-11-21; done
**Why:** in Phases 5R and 6 the operators do as well without the encoder (z = 0) as with it: 3.49 vs 3.48
at one step, and stock error 16.0% vs 16.2% after 8 weeks. Reading the generator shows three reasons. These
are properties of the pilot data, not proof that the encoder is useless:
1. **The answer key is an input (leak).** The generator decides a late or short delivery from the supplier's
   true OTIF and availability for that week (`datagen/supply.py:_supplier_response`). Those exact values are
   written to `tx_supplier_performance` and fed to the lead-time head (`otif`, `availability` in
   `LEADTIME_FEATURES`) and to the encoder's supplier nodes. A real planner never sees them; they see
   realised deliveries. The leakage test (5.6) did not catch this, because the columns are tagged EXOGENOUS
   (assumed known).
2. **Cross-item effects are already exact.** Rationing a shared material and the bill-of-materials
   explosion are computed by the fixed calculations; the proportional baseline sees every competing plan.
   The encoder's 4% allocation gain is the remaining part (product priority).
3. **No hidden cause is shared between nodes.** Every random effect is either in the item's own inputs or
   independent noise. Nothing hits several suppliers at once and shows only through their deliveries.

Also borderline: the week's capacity input includes an unplanned breakdown in the week it starts, which a
planner learns of only during that week (the generator's own planner uses `known_capacity_factor`).

**Order:** A → B → D → C (C needs new data, so it comes last). Test weeks 222–260 stay untouched throughout.

**Decisions (recommended first):**
- **DA1 Replacement for the true OTIF / availability.**
  - (rec.) The supplier's realised record: on-time share, fill rate and realised minus quoted lead time,
    over the last 4 and 13 weeks. The 4-week columns already exist (`TRAILING`); 13-week is new.
  - Alt.: last month's published scorecard (the true values, lagged 4 weeks and rounded to 5 points).
- **DA2 Capacity known at the start of week k.**
  - (rec.) Nominal + overtime − announced outages − breakdowns that started before week k. This is the
    generator's `known_capacity_factor(made = k−1, target = k)`. The production head then has to absorb
    a breakdown in its first week.
  - Alt.: keep the current input (breakdown known in its first week).
- **DC1 Hidden shared cause for test C.**
  - (rec.) A shared sub-supplier for S4 (motor) and S5 (seal kit). 2–3 episodes per history, 4–10 weeks
    each. It lowers both suppliers' real OTIF; S5 is hit first and S4 2–3 weeks later.
  - Not shown in any OTIF or availability input, not logged in `events_ground_truth`.
  - It shows only in realised deliveries, so S5's late orders are an early warning for S4. The encoder can
    see this through the graph (S5 → seal kit → pumps ← motor ← S4); the version without the encoder,
    which reads only S4's own record, cannot.
- **DR Decision rule.** Keep the encoder as the default only if, on histories not used in training, it beats
  the no-encoder version by ≥ 5% on at least one of:
  - allocation error on rationed rows;
  - late-order log loss;
  - 8-week stock error in the back-test;
  
  and is not worse by > 2% on any. That must hold in A (or in C, if A shows no gain). Otherwise the
  no-encoder version becomes the default; the encoder stays as an option and is re-tested on real data.

**Tasks:**
- **6E.A Remove the leak** `[x]`
  - A.1 Drop `otif` and `availability` from `LEADTIME_FEATURES`, and from the encoder's supplier node
    inputs (`feature_roles`: new role `HIDDEN`, kept in the tables for KPIs and tests, never a model input).
    Add the DA1 columns to the lead-time features (training from history; rollouts from the order book's
    trailing statistics, `trailing_supplier`).
  - A.2 Capacity input per DA2, for both training rows and `WeekValues.of`. The bookkeeping still uses the
    real capacity.
  - A.3 Leakage test: garbling `otif`, `availability` or a breakdown's first-week capacity must leave every
    operator and encoder input unchanged.
  - A.4 Retrain compact-16 and the no-encoder version, 5 copies each, on 20 histories
    (`compare_operators.py`, slices seen / unseen / disruption). Rerun the Phase 6 back-test with both.
  - A.5 Expected: both get worse on delays (the honest level), and the gap between them shows how much
    supplier health the encoder can infer from the delivery record.
- **6E.B Best possible score (ceiling)** `[x]` — `scripts/ceiling.py`, from the generator's own random
  setup (exact, as the data is synthetic):
  - B.1 Delay: the true probability of each delay class and the expected fill for every order (true OTIF,
    availability, drift, freight, order size, `late_weeks` / `early_prob`). Report the Brier score, log loss and
    AUC of the truth, i.e. the best any model can do.
  - B.2 Allocation: the generator's water-fill with the true priorities (≈ 0 error), and with the priority
    a planner could know. The difference is what the missing priority information is worth.
  - B.3 Production and yield: the noise-free expected outcome from the generator's mean efficiency and yield.
    The remaining error is pure noise.
  - B.4 Report as headroom: (model error − ceiling) / (baseline error − ceiling), for the current models and
    for the A models. If the no-encoder version is already near the ceiling, no encoder can help on that data.
- **6E.D Shuffled graph** `[x]` — retrain compact-16 (5 copies) on the A data with the links randomly
  rewired (same number of links per type and per node, different neighbours). If it scores like the
  real graph, the encoder is not using the structure.
- **6E.C Hidden shared cause** `[x]` (partial-truth model not built, see results)
  - C.1 Generator option `subtier` per DC1, off by default. With it off, the current 20 histories regenerate
    byte-identically (test).
  - C.2 New data version: 20 histories with it on, in `data_subtier/` (graph, triples and KPIs alongside it).
    The current `data/` stays untouched, and the viewer keeps showing it.
  - C.3 Rerun A.4 (both versions, 5 copies) and B on it. Also check against a "partial truth" model, which
    is given the sub-supplier state, as the upper bound.
- **6E.R Report + decision** `[x]` — results table here (A, B, C, D), the DR verdict, and the follow-ups:
  - 7.3 and 7.5 start from the kept version;
  - the Phase 5R ensemble and the Phase 6 back-test are replaced by the A versions (the old numbers are
    kept as a "with leak" reference column).
- **6E.T Tests + review** `[x]` — full suite, ruff on new files, coverage ≥ 80%.

**Results** (2026-11-20):
- **Changes from the plan:**
  - Histories 0–14 train, and 15–19 are held out entirely (scored on weeks 2–221). In Phase 5R/6 all 20
    trained, so their "unseen seeds 5–19" slice was not unseen for the 20-history models; the −5% "on unseen
    histories" in 5R.8 is withdrawn.
  - A.4 uses `scripts/encoder_value.py`, not `compare_operators.py`.
  - The capacity limit (projection) keeps the real capacity; only the operators' inputs use planned capacity.
  - The C.3 partial-truth model was not built; B's ceiling serves as the upper bound.
- **Files:**
  - `operators/known.py`: supplier record from history tables or from the order book (equal in all 260 weeks);
    planned capacity from `tx_supply_plan_lines` lag 1.
  - Feature role `HIDDEN`; the scaler zeroes hidden columns.
  - `diagnostics/ceiling.py`, with the generator's diagnostics `trace` hook (output unchanged).
  - `diagnostics/shuffle.py`.
  - Generator option `subtier` (off by default; seed 0 regenerates byte-identically). `config/data_gen_subtier.yaml`
    → `data_subtier/`, 20 histories, built under `artifacts/data_subtier/`; exact replay holds on all 20.
  - Scripts: `encoder_value.py`, `ceiling.py`, `backtest_rollout.py --models --held-out --data-root`.
  - Suite: 310 pass (1 skipped), coverage 98%.
- **B on the current (with-leak) models** (validation weeks, all 20): fill was at the ceiling (true
  availability was an input), but delay was far from it even with the true OTIF. Log loss: model 0.605,
  prior 0.622, truth 0.474; AUC 0.65 vs 0.77. The unquoted lead-time drift is one cause: it shows only in
  realised deliveries.
- **Held-out histories 15–19, 5 copies each** (ensemble; units unless stated):

  | | Encoder | No encoder | Shuffled graph (D) | Best possible (B) | Rule / prior |
  |---|---|---|---|---|---|
  | A: allocation, rationed rows | 9.46 | 9.34 | 9.25 | 2.89* | 14.7 |
  | A: late-order log loss | 0.627 | 0.634 | 0.619 | 0.514 | 0.659 |
  | A: late-order AUC | 0.68 | 0.69 | 0.67 | 0.80 | — |
  | A: production | 1.31 | 1.29 | 1.37 | 1.07 | 1.70 |
  | A: fill | 23.2 | 23.2 | 23.2 | 9.3 | 23.2 |
  | A: stock after 8 weeks (back-test) | 13.2% | 13.1% | — | — | 16.1% |
  | C: allocation, rationed rows | 8.66 | 8.65 | — | 2.53* | 14.9 |
  | C: late-order log loss | 0.678 | 0.681 | — | 0.566 | 0.708 |
  | C: log loss, sub-supplier episode weeks (80 orders) | 0.845 | 0.790 | — | — | 0.796 |
  | C: AUC, episode weeks | 0.49 | 0.65 | — | — | — |
  | C: stock after 8 weeks (back-test) | 15.3% | 15.4% | — | — | 17.9% |

  \* With the weekly priority draw unknown. Back-test: 61 start weeks (31–211, every 3rd) × 5 held-out
  histories × 8 weeks.
- **DR verdict after A–D (superseded by the final verdict below): the encoder fails.**
  - Encoder gain over no encoder, A: rationed allocation −1.3%, late-order log loss +1.1%, 8-week stock −0.8%.
  - Same in C: −0.1%, +0.4%, +1.0%.
  - None reaches +5%. The shuffled graph does as well as the real one (D). In C the encoder does not pick up
    the hidden shared cause, and is worse than the prior in episode weeks.
- **Findings:**
  1. Removing the leak made fill uninformative: every model predicts "delivers in full", with headroom
     100% (23 vs 9 units achievable). Delay: the models close only about 20% of the prior-to-truth gap.
     There is a lot left to learn, and neither version learns it.
  2. **Root cause (user's point, 2026-11-20):** the guide defines operators as z + action + ξ (guide §Phase 5).
     The heads also get state directly: available stock (proportional share, material cover) and the supplier
     delivery record. So the "no encoder" version still has the state and z is redundant. The comparison
     above is "encoder vs hand-made state features", not "can z carry the state". → 6E.E.
- **6E.E Operators as specified** `[x]` approved and done 2026-11-21. z(item) is joined with z(line) for
  made items and z(supplier) for bought items (heads read 2 × 16 numbers).
  - **Built:**
    - Head feature sets "full" / "spec" (`features.SPEC_INPUTS`, `head_columns`). Spec heads read only
      action + exogenous, plus the same-week chain: production gets the allocation just made, yield gets
      the units started.
    - The proportional rule stays fixed arithmetic in the allocation output.
    - `model.item_context`.
    - The supplier record (4- and 13-week) is on the encoder's supplier nodes (`known.with_supplier_record`;
      in rollouts from the order book). Rollout encoding equals training encoding (test). Encoder: 3,088 weights.
  - **Results** (held-out histories 15–19, 5 copies each, ensemble; units unless stated):

    | | Encoder, spec inputs | z = 0, spec inputs | No encoder, hand-made inputs (A) | Rule / prior |
    |---|---|---|---|---|
    | Allocation, rationed rows | 14.46 | 14.27 | 9.34 | 14.7 |
    | Production | 1.29 | 1.49 | 1.29 | 1.70 |
    | Yield | 1.29 | 1.47 | 1.29 | 1.31 |
    | Late-order log loss | 0.618 | 0.616 | 0.634 | 0.659 |
    | Fill | 23.2 | 23.2 | 23.2 | 23.2 |
    | Stock after 8 weeks (back-test) | 13.0% | 13.5% | 13.1% | 16.1% |

  - **Findings:**
    - The encoder carries what production and yield need: it matches the hand-made inputs and beats the
      no-state floor by about 13%. Part of this may be item identity (the spec floor has no master data).
    - It does not carry the cross-item stock situation behind rationing: no better than the proportional
      rule. The hand-made cover / material-share inputs are worth about a third of the error.
    - The supplier record adds nothing in either form: the spec versions are slightly better on delays.
    - In rollouts the fixed capacity / materials projection absorbs most of the allocation gap: 8-week stock
      error 13.0% vs 13.1%.
- **DR verdict (final, 2026-11-21): the encoder fails; the no-encoder version (A, hand-made inputs) is the
  default.** The encoder stays an option, to be re-tested on real data.
  - Encoder gains, by comparison (rationed allocation / late-order log loss / 8-week stock; +5% needed, no
    more than −2% allowed):
    - A, encoder vs no encoder: −1.3% / +1.1% / −0.8%.
    - C, same: −0.1% / +0.4% / +1.0%.
    - E, spec encoder vs no encoder: −55% / +2.6% / +1.3%.
    - E, spec encoder vs spec z = 0: −1.3% / −0.3% / +4.0%.
  - None reaches +5%.
  - Follow-ups:
    - 7.3 / 7.5 start from the no-encoder A models (`artifacts/operators_6e/mlp/features-only`).
    - The Phase 5R ensemble and the Phase 6 back-test are superseded by the A versions (the old numbers stay
      as the "with leak" reference).
    - Open ideas, not tasks yet: the supplier record could be dropped from the heads (E shows it adds
      nothing); rationing needs either the hand-made cover inputs or an encoder variant that passes
      quantities, not means, along the bill of materials.
  - Suite: 314 pass (1 skipped), coverage 98%.

**Acceptance:**
- No model input carries the generator's hidden values (A.3 test).
- Ceiling report for the current and A models.
- Encoder vs no-encoder vs shuffled graph on the same rows, 5 copies each, on unseen histories.
- C data passes the Phase 1/2/4 checks (graph build, triples, exact replay).
- A recorded DR verdict.

**Risk:** after A, every model's delay scores will look worse. That is the honest level, not a regression.
The receipts error in the back-test (31–37%) may not improve.
**Not in this phase:** rollout training (7.1), uncertainty calibration (7.6), open-order delays (7.7).

## Phase 6F — A world encoder: rich z_t, conditioned on the plan `[ ]` — approved 2026-11-22, in progress
**Goal (user, 2026-11-22):** the encoder is part of the design. z_t must carry a rich picture of the
network at the close of week t: positions, what happened (events, decisions) and trends building up.
Given this week's plan and the known exogenous values, the model must pass the right information to
the operators so their predictions follow any change in plan or conditions.
Data: `data_large` (Phase 0e). **Training on seeds 0–2 only (15 years)**; seeds 3–7 are scoring only;
test weeks 222–260 untouched.

**Design: three stages**

| Stage | Input | Output |
|---|---|---|
| 1. Memory encoder | snapshot at the close of week t + last 8 weeks per node + frozen plans | z_t (all node types) |
| 2. Conditioning layer | z_t + week t+1 plan (starts, POs) + known exogenous (planned capacity, quotes, forecast, prices) | h_t, spread over the graph |
| 3. Operators | h_t (item joined with its line / supplier) + the item's own action and exogenous | real units |

z_t is computed once per week; each candidate plan or scenario reruns only stage 2 (Phase 9).

**What is missing today and is added (decided 2026-11-22):**
- A. Information in the graph
  - A1 this week's plan in the graph (stage 2) — rationing cannot be learned without it.
  - A2 frozen plans / plan of record per item, next 4 weeks (planned starts, firm receipts, requirement).
  - A3 S&OP decisions in force (priority boost; consensus change is in A2's requirement).
  - A4 backlog split: due now vs deferred to quarter-end.
  - A5 per-part supplier exposure: overdue open quantity and weeks to the next promise (each part has
    one supplier, so this sits on the part node).
- B. History
  - B1 last 8 weeks per node: items — use (demand or consumption), supply (receipts + output),
    shortfall (backlog added / plan cut / late receipts); lines — utilisation, outage share; suppliers —
    orders received, late, short; plus the 4 / 13-week supplier record.
  - B2 recurrent memory z_t = f(z_{t-1}, snapshot) — after the first comparison.
- C. Encoder design
  - C1 messages weighted by bill-of-materials quantity; C2 sum + mean + max aggregation;
  - C3 3 layers; C4 latent 32; C5 residual connections (keep absolute amounts); C6 a learnable
    identity per node (the network is fixed).
- D. Training
  - D1 the encoder's own targets from z_t: next-week stock, shortfall, binding material, line use,
    supplier lateness; D2 rationed rows x3, late orders x2; D3 multi-week training (Phase 7.1, later);
    D4 seeds 0–2 only.
- E. Operators read h only: E1 own action + exogenous (spec inputs, no hand-made ratios);
  E2 allocation sees competing items through stage 2; E3 lead time reads the part joined with its
  supplier.

**Tasks:**
- 6F.1 Rich state inputs (A2–A5, B1): `hgwm/encoder/rich_state.py`; feature roles for every new column.
- 6F.2 Conditions of week t+1 (A1 + known exogenous): `hgwm/operators/conditions.py`, held in the graph
  bank next to the state rows.
- 6F.3 World encoder (C1–C6, stages 1–2) + aux heads (D1): `hgwm/encoder/world.py`; operator model
  `WorldOperatorModel` (stage 3, E1–E3); save / load.
- 6F.4 Training: aux loss + emphasis weights (D1, D2); script `scripts/world_encoder.py`.
- 6F.4b Pre-training (user, 2026-11-23), then fine-tuning; seeds 0–2 train weeks only, as before:
  1. Pre-train stages 1–2 alone, no operator heads, on targets taken straight from the transactions
     (no extra labels): the side targets (next-week stock, shortage, bottleneck part, line use,
     supplier lateness) plus next week's history row per node (use, supply, short; receipts, late,
     short receipts; utilisation, outage).
  2. Fine-tune with the operator heads two ways: (a) encoder frozen, heads only; (b) all weights, with a
     lower learning rate for the encoder (e.g. ÷10).
  3. Compare with end-to-end training on seeds 3–7 (6E measures, 3 copies): rationed allocation,
     production, yield, late-order log loss; plus best epoch and train-vs-validation gap (memorising).
  `--pretrain` / `--finetune frozen|full` in `scripts/world_encoder.py`; pre-trained encoder saved
  under `artifacts/operators_6f/pretrain/`.
  - Built (2026-11-23): `hgwm/encoder/pretrain.py` (next-week state of every node, 36 item / 12 line
    / 11 supplier columns, history columns excluded, + side targets; early stopping on validation
    weeks), `encoder_lr_scale` in `OperatorTrainConfig` (0 = frozen, 0.1 = encoder at lr/10),
    `--pretrain --finetune full|frozen` in `scripts/outlook_6g.py` (the 6G script trains the same
    world model + operators + outlook heads); 2 tests. Running on v3.1, compact inputs, 3 copies,
    with and without history; compared with end-to-end training (`artifacts/outlook_6g_compact`).
  - Results (2026-11-23; held-out seeds 3–7, 3 copies, compact inputs; `artifacts/outlook_6g_pretrain`,
    logs `artifacts/outlook_6g_pretrain_full.log` / `_frozen.log`). Pre-training: best epoch 32–94,
    80–170 s per copy.

    | measure (lower better, AUC higher) | A | end-to-end snap | **pre-train + full, snap** | pre-train + full, hist | pre-train + frozen, snap |
    |---|---|---|---|---|---|
    | rationed allocation units | **8.26** | 9.50 | 9.07 | 9.09 | 9.87 |
    | production units | 1.32 | 1.26 | 1.21 | 1.23 | **1.17** |
    | yield units | 1.44 | 1.37 | **1.37** | 1.37 | 1.39 |
    | delay log loss | 0.657 | 0.631 | **0.629** | 0.631 | 0.640 |
    | P(late) AUC | – | 0.720 | 0.732 | 0.733 | 0.734 |

    - Pre-train + full fine-tune is the best world model on all four 6F operators: it beats A on
      production, yield and delay, but A still wins rationed allocation (8.26 vs 9.07).
    - Outlook (snapshot, vs end-to-end): better on 8 of 17 (all of G1, both G5, sop trim / realloc /
      expedite), worse on 5 (both G3 demand, disp_lump, bl_cleared, sop_overtime), tied on 4. G2 unchanged.
    - Frozen: worse overall; ss_boost fails (1.59 × the rule) and demand gets worse. The heads need the
      encoder to adapt.
    - History vs snapshot: pre-training removes history's over-fitting (delay 0.631 vs 0.681 end-to-end)
      but history still adds nothing.
    - **Decision: pre-train + full fine-tune, snapshot inputs = the default world model for 6F.8.**
  - Then (user, 2026-11-23): option 1 — 6F.8 rollouts, then 6F.7 what-ifs (the core use case).
- 6F.5 Comparison (F4) on seeds 3–7, 3 copies each: world encoder vs hand-made inputs (A, z = 0)
  vs the no-state floor; 6E measures (rationed allocation, late-order log loss, production, yield).
- 6F.6 Diagnostics: F1 probes (does z_t hold history: recent lateness, demand trend, decisions in force;
  trained vs untrained); F2 training health (gradient per layer, weight movement, effective rank, use of
  z); F3 direct-training check.
- 6F.8b Calibrated bands (user, 2026-11-23: before 6F.7). Today only the delay is sampled, so the P10–P90
  band holds the actual 55% (stock) / 30% (production) of the time vs the 80% target.
  1. Residual pools — `hgwm/transition/residuals.py`. Per operator (granted share, throughput, yield,
     fill), keep the one-week residuals (actual − predicted), binned by the predicted value (about 10
     quantile bins), so a prediction near 1 draws small residuals and a rationed one draws large ones.
     - Fitted on the training seeds' validation weeks (183–221 of seeds 0–2; never the scoring seeds
       3–7), pooled over the 3 copies (each against its own prediction).
     - Saved next to the models (`residuals.json`).
  2. Sampling in rollouts: `WorldOperators(noise=...)`; each path draws prediction + residual (clipped to
     [0, 1]) for allocation, throughput, yield and fill, using the same generator as the delay (so paths
     are reproducible).
  3. Check on validation: back-test seeds 0–2, starts 183–213. If coverage is still well below 80%
     (errors that persist across weeks), add one persistent draw per path and item (a residual held for
     the whole horizon, mixed with weekly draws), and fit that mix on validation only.
  4. Report on held-out seeds 3–7 (same back-test as 6F.8): coverage per quantity at 1 / 4 / 8 weeks and
     the median error (should not get worse).
  5. Tests: residual pools reproduce the binned spread; sampled outputs stay in [0, 1]; the same seed
     gives the same paths; with noise off the rollout equals 6F.8.
  - Built (2026-11-23):
    - `hgwm/transition/residuals.py`: `ResidualPool` (binned residuals), `ResidualPools` (+ persistent
      share; save / load), `OpenOrderPool` + `sample_open_orders`.
    - `WorldOperators(noise=...)`; `ensemble_rollout(prepare=...)`.
    - `scripts/fit_residuals.py` → `artifacts/outlook_6g_pretrain/mlp/snapshot_full/residuals.json`.
    - `--noise` / `--persistent` in `scripts/backtest_rollout.py`.
    - 3 tests (10 in `test_world_rollout.py`).
  - Fitted on seeds 0–2 validation weeks (residual sd): allocation 0.063 (0.16 when rationed, 0 when the
    prediction is 1), throughput 0.014, yield 0.016, fill 0.078; open POs (1,962): 22% late,
    10% short.
  - Validation back-test (seeds 0–2, starts 183–213 every 3rd), P10–P90 coverage at 1 / 4 / 8 weeks:

    | step | stock | production | receipts | in transit |
    |---|---|---|---|---|
    | operator residuals only | – / 52 / 68% | – / 71 / 77% | – / 77 / 85% | – / 79 / 82% |
    | + persistent share 0.5 | – / 53 / 71% | – / 70 / 77% | – / 77 / 84% | – / 81 / 84% |
    | + open-order outcomes (**chosen**, persistent 0) | 63 / 74 / 77% | 76 / 79 / 78% | 92 / 87 / 86% | 83 / 85 / 83% |

    - The missing spread was mostly the orders already open at the start, assumed to arrive on their
      promise in full.
    - The persistent share added little, so it stays at 0.
  - Held-out report (2026-11-23; `artifacts/rollout_6f_bands`; same back-test as 6F.8, seeds 3–7):

    | quantity | coverage 1 / 4 / 8 wk, before → after | median error % at 4 / 8 wk, before → after |
    |---|---|---|
    | stock | 11 / 27 / 55 → **65 / 75 / 76** | 18.1 / 22.5 → 18.2 / 23.7 |
    | production started | 12 / 22 / 30 → **79 / 80 / 80** | 9.8 / 10.2 → **9.2 / 9.9** |
    | receipts | 88 / 62 / 67 → **94 / 87 / 88** | 38.7 / 34.5 → 39.2 / 35.2 |
    | in transit | 55 / 58 / 63 → **83 / 85 / 85** | 8.5 / 8.5 → 8.7 / 8.6 |
    | backlog | 96 / 95 / 95 → 99 / 98 / 97 | 32.0 / 47.3 → 30.7 / 56.6 |

    - Bands are now close to the 80% target on held-out seeds (stock 75–76% from week 4; production
      80%). Stock at 1 week is still narrow (65%).
    - The median moved slightly: production is better, while stock (+1.2 points at 8 weeks, now just
      above A's 23.2%), receipts and backlog are a little worse.
    - Option: take the central estimate from the noiseless paths (delay only) and the band from the noisy
      paths. Not done yet.
- 6F.7 What-if test: re-run the generator with one change (Line2 −50% for 2 weeks, S4 quote +2, a demand
  spike) and check that predictions move the way the simulated outcomes do.
  Detailed tasks (proposed 2026-11-23, approved 2026-11-23):
  1. 6F.7.1 Scenario spec — `hgwm/scenarios/spec.py`: a scenario = start week t0 + one or more changes,
     each written as a generator event (`EventSpec`: type, weeks, targets, magnitude, announced or not).
     - Line outage: line, weeks, capacity share lost.
     - Supplier: quote change (`lead_time_requote`) or late deliveries vs the quote (`lead_time_drift`),
       or availability (`supply_short`).
     - Demand: `demand_spike` / `demand_dip` on items or families.
  2. 6F.7.2 Ground truth — generator hook `generate_seed(..., extra_events=...)`: the same seed with the
     extra event appended. Random streams are unchanged, so the run is identical before the event (test).
     Re-generate only the scenario seed; outputs go to `data_scenarios/<scenario>/seed_k`, then the ETL.
  3. 6F.7.3 Model side — `apply_scenario(exogenous, scenario)`: the same change on the rollout's weekly
     inputs (capacity / known capacity, quotes, demand), with announcements honoured (an unannounced
     outage is not in known capacity in its first week).
  4. 6F.7.4 Which actions — two runs per scenario:
     - **(a) the scenario run's actual decisions** (the generator's planner reacted). Both sides see the
       same plan, so this is the fair test of the model's physics.
     - **(b) the frozen base plan** (nobody reacts). No ground truth exists; reported as the unmitigated
       impact, and compared with (a) to show what re-planning recovered.
  5. 6F.7.5 Measures — the scenario effect = scenario − base, per week and item, for stock, backlog,
     shipments, production and receipts; model (paired paths, same random numbers) vs generator.
     - Direction: the share of materially affected item-weeks where the signs agree.
     - Size: model effect / generator effect on totals (target 0.5–2×).
     - Band: the generator effect inside the model's P10–P90 effect band.
     - Timing: the week of peak impact and of recovery.
  6. 6F.7.6 Runs: 3 scenarios (Line2 −50% for 2 weeks unannounced; S4 deliveries +2 weeks late vs quote
     for 4 weeks; pump demand +50% for 2 weeks) × held-out seeds 3–7 × 3 start weeks (avoiding other
     events) = 45 runs, 8-week horizon. Snapshot world model with calibrated bands (6F.8b), plus A and
     the fixed rules for reference.
  7. 6F.7.7 Tests: identical-before-event check; `apply_scenario` changes only the named inputs and weeks;
     a zero-size scenario gives zero effect.
  Accept when direction agreement ≥ 80% and total size ratios fall within 0.5–2× for each scenario type.
  Built (2026-11-23):
  - `hgwm/scenarios/spec.py`: `Scenario(name, start, events)`; builders `line_outage`, `late_deliveries`
    (lead_time_drift), `requote`, `supply_short`, `demand_change`. A change that is felt or announced at or
    before the start week is rejected.
  - `hgwm/datagen/generate.py`: `generate_seed(..., extra_events=())`. All random numbers are drawn up
    front in fixed-size arrays, so adding an event does not shift them (test: a zero-size event leaves
    every table unchanged).
  - `hgwm/scenarios/ground_truth.py`: `build_scenario_dataset` (generate + ETL to
    `data_scenarios/<type>_t<t0>/seed_k` and `artifacts/data_scenarios/.../graph/seed_k`, cached),
    `start_differences` (everything the model reads at t0, base vs scenario), `seed_calendar`.
  - `hgwm/scenarios/apply.py`: `apply_scenario(exo, scenario, index)` edits capacity / outage share /
    known capacity (unannounced: known from the week after it starts, as the generator's planner), quotes,
    availability, demand. `ScenarioOperators` wraps any week operators for changes with no input column:
    orders placed in the window arrive `k` weeks late / are filled to at most the availability.
  - `hgwm/scenarios/measures.py`: direction, band, size, slope, timing (definitions in the module).
    Material cell: |generator effect| ≥ max(1 unit, 5% of the base value). Size = Σ over weeks of
    |total effect over items|, model / generator.
  - `scripts/whatif_6f7.py`: start weeks per seed and type = one per third of weeks 40–213, clear of the
    seed's own related events (±4 weeks; S4 also hidden sub-tier episodes). Runs base, (a) and (b) for the
    world model (calibrated bands, 3 copies × 20 paths), A and the rules, with paired random numbers.
    Primary cells: Line2 outage → production started of Line2 items; S4 late → receipts of S4 items (D, L);
    farm-pump spike (A–A6 +50%, 2 weeks) → shipments of A–A6.
  - Tests `tests/scenarios/test_scenarios.py` (8): spec checks; zero-size event leaves the generator
    unchanged; history identical before the event; `apply_scenario` changes only the named inputs and
    weeks; zero-size scenario → zero effect; late/short overrides only in the window; measures.
  - Checks on the smoke run (seed 3): start identical; `apply_scenario` reproduces the scenario world's
    capacity and known capacity exactly; demand within 1 unit (rounding).
  Results (2026-11-23; `artifacts/whatif_6f7`, 45 runs = 3 types × seeds 3–7 × 3 starts, 8 weeks).
  All 45 starts identical to base; `apply_scenario` matched the scenario world's inputs (demand ±1 unit).
  Run (a), primary cells (directly affected items); direction / P10–P90 band / size:

  | Scenario | World model | A | Rules |
  |---|---|---|---|
  | Line2 −50%, 2 wk | 0.98 / 0.81 / 0.93 | 0.97 / 0.11 / 0.98 | 0.96 / 0.27 / 1.02 |
  | S4 +2 wk late, 4 wk | 0.97 / 0.91 / 0.68 | 1.00 / 0.21 / 0.72 | 0.79 / 0.79 / 0.97 |
  | Farm pumps +50%, 2 wk | 0.97 / 0.89 / 0.92 | 0.93 / 0.79 / 0.93 | 0.90 / 0.75 / 0.92 |

  - **Accepted for all three types** (world model: direction ≥ 0.97, size 0.68–0.93).
  - All cells (every item and quantity): world-model direction 0.83 / 0.94 / 0.90 and band 0.52 / 0.68 / 0.83
    (A 0.77 / 0.90 / 0.88 and 0.25 / 0.34 / 0.37) — the bands are where the world model is clearly better.
  - In (a) the plan is given, so the direct effects are mostly arithmetic: the rules get the size right too.
  - Weak spots: S4 lateness is under-sized (0.68; the generator also loses the 1-week-early deliveries
    and its late tail differs); Line2 outage knock-on to shipments / backlog of pumps is poor (27 and 17
    cells, direction 0.59 / 0.65) and Line2 stock bands are narrow (0.37).
  - (b) frozen plan vs (a): Line2 outage, production of Line2 items over 8 weeks −2,666 units with nobody
    reacting vs +2,481 with the planner's catch-up (generator +2,412). Farm-pump spike: shipments +4,124 vs
    +4,371; S4: receipts −14,763 vs −14,708 (the planner does not react within 8 weeks).
- 6F.7b Supplier delay as a stated shift of deliveries, scored on its knock-on effects
  (proposed 2026-11-23, approved 2026-11-23; built and run 2026-11-24 — **not accepted**, see results).
  **Why (user, 2026-11-23):** a supplier delay the user states is an input, not something to predict:
  "S4 is 2 weeks late" should move the expected deliveries by 2 weeks. Today it does so only for
  orders *placed* in the window (the generator's `lead_time_drift`). With S4's 5-week quote those
  arrive from week 6, so weeks 1–5 are untouched, and orders already open at the start are not moved.
  The +2 is also added on top of the model's own delay, which can be "1 week early", so some orders end
  up only 1 week late (the 0.68 size in 6F.7). Scoring receipts then mostly checks arithmetic; the
  value is in the knock-on: who runs short, how scarce parts are rationed, production, shipments, backlog.
  1. 6F.7b.1 Generator event `delivery_delay` (supplier, due weeks, k): every purchase order from the
     supplier whose promised week falls in the window — already open at the start or placed during
     it — arrives at max(its arrival, its promised week) + k (k weeks late, never early). Applied when
     the order is created (the calendar is fixed), so no random number changes. Unannounced: the
     planner sees it only as late receipts, as today. (An announced version needs planner logic and
     comes with the rule policy, below.)
  2. 6F.7b.2 Model side: `supplier_delay(...)` in `hgwm/scenarios/spec.py`, applied the same way to
     - the start state's open orders from the supplier with a promised week in the window (after
       the open-order sampling of 6F.8b), and
     - new orders whose promised week falls in the window (lead time = max(predicted, quote) + k).
     The delay itself is then exact; the model only predicts what follows.
  3. 6F.7b.3 Scoring on the knock-on, not on the given receipts:
     - items that use the supplier's parts: S4 → D (pumps A6, B4) and L (motors M1, M2 → the pumps
       built on them), taken from the bill of materials;
     - quantities: allocation shortfall (plan − allocated; added to the rollout series), production
       started, stock, pump shipments and backlog;
     - receipts of D and L reported only as a check (model vs generator within ~5%, by construction).
  4. 6F.7b.4 Runs: S4 +2 weeks for deliveries due in 4 weeks; seeds 3–7 × 3 starts (as 6F.7); world
     model, A and the rules; (a) the scenario's actual decisions and (b) the frozen plan; 8 weeks.
  5. 6F.7b.5 Tests: a zero-size delay changes no generator table; history identical before the window;
     only the supplier's orders due in the window move, never earlier; the start-state shift keeps every
     quantity (only arrival weeks change).
  Accept when the receipts check holds and, on the knock-on cells, direction ≥ 80%, size 0.5–2× and
  P10–P90 band coverage ≥ 70%.
  **Not in this task (next, separate approval):** the planner's response and alternative actions —
  a closed-loop rule policy in the rollout (raise POs from reorder points that use the known delay,
  expedite, re-plan, allocation priority; checked against the generator planner's orders, expedites and
  shortfalls), then comparing options ("do nothing" / expedite / order early / prioritise solar pumps)
  on cost and service.
  Built (2026-11-24):
  - Generator: event type `delivery_delay` (`config.SUPPLIER_EVENTS`, `events.describe`);
    `supply.delayed_arrival` / `delay_open_orders`: open orders due in the window are moved at the very
    start of its first week (expedites read the true arrival, so moving them at creation would change
    decisions before the window); orders placed from then on are moved when placed. No random number
    changes; without the event the data regenerates identically (119 datagen tests pass).
  - Model: `spec.supplier_delay`; `apply.delay_open_orders` (start state, after the open-order sampling)
    and `ScenarioOperators.delayed_lead` (new orders: max(lead, quote) + k when they would arrive in the
    window).
  - `scripts/whatif_6f7.py --scenarios s4_delay`: knock-on cells from the bill of materials (S4 → D, L →
    A6, B4, M1, M2 → the pumps built on M1 / M2): production started, stock, pump shipments and backlog;
    receipts of D and L as the check. Measures now total per quantity (stock and backlog never added).
  - Deviation: no separate "allocation shortfall" series. In run (a) both sides share the plan, so
    plan − started moves exactly as started does; started is scored instead.
  - Tests (+3, 11 in `tests/scenarios`): generator moves only S4 deliveries due in the window, by
    max(arrival, promise) + k, history identical before it; start-state shift keeps every quantity;
    new orders shifted only when due in the window; zero-size delay changes nothing.
  Results (2026-11-24; `artifacts/whatif_6f7b`, 15 runs = seeds 3–7 × 3 starts, 8 weeks, run (a)):

  | Knock-on cells (699) | World model | A | Rules |
  |---|---|---|---|
  | Direction | **0.77** | 0.69 | 0.64 |
  | P10–P90 band | **0.62** | 0.24 | 0.10 |
  | Size | 0.67 | 0.85 | 0.92 |
  | Receipts check: total (gen −4,635) / weekly size | −4,684 / 0.83 | −4,039 / 0.99 | −4,765 / 1.01 |

  - **Not accepted:** direction 0.77 (< 0.80) and band 0.62 (< 0.70). The world model is the best of the
    three but under-sizes the knock-on (0.67; pump backlog +590 vs +1,350, motor M1 stock −3,960 vs
    −7,310).
  - Receipts: totals agree within 1%; the weekly size 0.83 comes from the open-order sampling (each path
    has its own arrival weeks, so which orders fall in the window differs by path and the mean is
    spread over weeks). The rules, with expected arrivals, match exactly (1.01).
  - **Diagnosis — rationing of the scarce part.** When laminations (L) are short, the generator cuts
    motor M1 (−370 started) and M2 (−115); the world model gets the split wrong (M1 +268, M2 −268), and
    so do A (M1 −94, M2 +262) and the rules (M1 +321, M2 −212). Total motor output: generator −485,
    world 0. The knock-on therefore hinges on the allocation operator in rationed weeks — the known
    weak spot (rationed allocation 9.07 vs A 8.26), not on the delay, which is now exact.
  - Next (not started): improve rationing of a shared scarce part (which item gets cut first), then
    re-run 6F.7b; the planner's response and action options stay a separate step.
- 6F.8 Rollouts: rebuild the new inputs inside the 8-week rollout (history buffer, conditions), then the
  8-week back-test.
  Detailed tasks (proposed 2026-11-23, awaiting approval); model = pre-train + full fine-tune, snapshot:
  1. 6F.8.1 Rebuild the world model's inputs from the rollout state — `hgwm/transition/world_inputs.py`.
     Each week, from the rollout state + order book + the week's plan:
     - the Phase 6 base columns (`rebuild_features`, already exact);
     - the 6F snapshot columns: pipeline by week, open orders, plan of record (next 4 weeks), backlog
       due / deferred, priority boost, weeks to quarter end, safety-stock boost left, line plans;
     - the week-k conditions (plan, orders, forecast, known capacity, quotes, prices) and the fixed
       rationing arithmetic (physics);
     - scaled with the training scalers and packed as one graph-bank row; history columns zeroed as in
       training.
     - Compact-history option (later, only if needed): a rolling buffer of per-week flows with the same
       2 / 4 / 13-week formulas.
     **Decision R1 (recommended):** rebuild with tensors from the rollout state (batched over paths), not
     by writing predicted weeks back into the transaction tables and re-running the pandas builders.
     The table route is exact by construction but about 100× slower for 100-path ensembles. Exactness is
     checked by test 6F.8.4a.
  2. 6F.8.2 World-model week operators — `hgwm/transition/world_operators.py`, the same `WeekOperators`
     interface as Phase 6's `ModelOperators`.
     - Encode once per week, then: allocation → production → yield for made items; delay class + fill for
       purchase orders, with the delay sampled (D5).
     - Yield now comes from the yield head (Phase 6 used a constant).
     - Bookkeeping, backlog and shipments are unchanged.
  3. 6F.8.3 Plans and outside values over the horizon (back-test): the actual plans, orders, capacity,
     quotes and demand from the data (Phase 6 D2). For what-ifs (6F.7) the planning question comes back
     (frozen base plan vs the generator's re-planning) and is decided there.
  4. 6F.8.4 Tests:
     - (a) Rebuild = ETL: on actual history, rebuilt inputs equal the training inputs for every column
       the model reads; all 8 seeds, at least 3 start weeks each.
     - (b) Oracle operators through the world rollout reproduce history over 8 weeks.
     - (c) World operators give non-negative, conserved states every week.
     - (d) Batched = one-by-one; the same seed gives the same paths.
  5. 6F.8.5 Back-test — extend `scripts/backtest_rollout.py`:
     - held-out seeds 3–7; start weeks 31–213, every 4th week; horizons 1 / 4 / 8; actual decisions;
       3 world copies × 20 delay samples; test weeks untouched;
     - compare world vs A (hand-made inputs) vs the fixed rules;
     - measures: stock, production, receipts, shipments, backlog, fill rate — median-path error in units
       and %, bias of the mean, P10–P90 coverage.
  Accept when 6F.8.4 passes and the world model's 8-week stock and production errors are no worse than
  A's (or the gap is explained).
  - Approved (user, 2026-11-23). Actions over the horizon: the policy (back-test: the actual decisions);
    what-ifs use the frozen base plan + the user's own changes first, and the rule policy (7.2) later.
  - Built (2026-11-23):
    - `hgwm/transition/world_inputs.py` (`WorldInputs`): base columns via `rebuild_features`; backlog
      due / deferred from the backlog lots; overdue PO qty / next promise from the order book; plan
      columns (POR, priority boost, weeks to quarter end, safety-stock boost, line plans) from the plans
      in force; week-k conditions from the actions + exogenous; physics via `allocation_features`;
      history zeroed; packed as a one-row-per-path `GraphBank`.
    - `hgwm/transition/world_operators.py` (`WorldOperators`, same interface as `ModelOperators`;
      learned yield).
    - `ModelOperators(learned_yield=True)` so model A also uses its yield head.
    - `scripts/backtest_rollout.py`: `--world`, `--world-variants`, `--learned-yield`, `--gen-config`.
  - Checks:
    - Dev check on data_large seed 3 (weeks 40 / 120 / 200, full and planner-known states): every
      non-history input, the conditions and the physics equal the training inputs exactly (0 mismatches;
      physics max diff 0.0).
    - A 20-path 8-week world rollout takes about 1 s.
    - Tests `tests/transition/test_world_rollout.py` (7): rebuilt rows = training inputs (full and
      known-only states); conditions + physics = training; rollout encoding = training encoding (end to
      end); non-negative and bounded; batched = one-by-one and reproducible; operators react to the plan.
      The oracle replay through the same rollout code is covered by `test_rollout.py`. All 51
      transition tests pass.
  - Back-test results (2026-11-23; `artifacts/rollout_6f`): held-out seeds 3–7, 46 start weeks each
    (31–211, every 4th), actual decisions, 3 copies × 20 delay samples; about 2.5 min per seed. Median-path
    error as % of actual (lower is better) at 4 / 8 weeks:

    | quantity | world (pre-train + full, snapshot) | A (hand-made inputs) | fixed rules | world P10–P90 coverage (8 wk) |
    |---|---|---|---|---|
    | stock | **18.1 / 22.5** | 18.4 / 23.2 | 20.4 / 25.7 | 55% |
    | production started | **9.8 / 10.2** | 10.4 / 10.7 | 10.8 / 11.4 | 30% |
    | receipts | **38.7 / 34.5** | 38.9 / 36.9 | 40.3 / 37.4 | 67% |
    | in transit | **8.5 / 8.5** | 8.7 / 8.9 | 9.1 / 8.9 | 63% |
    | backlog | 32.0 / **47.3** | **31.7** / 53.7 | 35.7 / 52.1 | 95% |
    | shipped (cumulative) | **1.5 / 1.4** | 1.5 / 1.4 | 1.7 / 1.6 | 90% |

    - **Acceptance criteria met:** the world model's 8-week stock (22.5% vs 23.2%) and production
      (10.2% vs 10.7%) errors are below A's. It is the best on every quantity at 8 weeks except shipments
      (rules 3.6%, world 3.9%, A 4.3%, all small).
    - **First time the encoder beats model A over a multi-week rollout** (Phase 6: the encoder tied or lost
      to features-only).
    - **Bands are too narrow** for stock (55%) and production (30%) vs the 80% target: only the delay is
      sampled, while allocation, production and yield are point predictions. Fix later (sample those
      operators or calibrate); this matters for the what-if bands.
    - Receipts remain the largest error (35–39%): the timing of orders already open at the start.

**Progress (2026-11-22):**
- Built: 6F.1 `hgwm/encoder/rich_state.py` (items 28 -> 69 inputs, lines 9 -> 33, suppliers 11 -> 41);
  6F.2 `hgwm/operators/conditions.py` (week-k plan, orders, forecast, known capacity, quotes, prices;
  aux targets); 6F.3 `hgwm/encoder/world.py` (MultiAggLayer: BOM-weighted sum + mean + max, residual,
  node identity; MemoryEncoder, ConditionLayer, WorldOperatorModel); 6F.4 emphasis weights, aux loss,
  `scripts/world_encoder.py` (seeds 0-2 train, 3-7 scored). Tests: `tests/encoder/test_world.py` (9).
- **Run 1 (3 copies): the world encoder failed** — held-out rationed allocation 13.19 units (rule 13.17,
  floor 13.03, model A 7.46); no gain on production, yield, delays.
- **Diagnosis:**
  1. ReLU units in the heads died on the unnormalised h (29 of 32 dead in the allocation head; its
     output stuck at the proportional rule). Fixed: LayerNorm on h, GELU in the world model's heads.
  2. h did not hold the rationing arithmetic (linear probe h -> proportional share R² −0.09 on
     validation; h -> rationing deviation 0.20, the same as item identity alone). Added D1 targets for
     h: the fixed rule's proportional share, material cover and capacity cover (targets only), and the
     heads read h plus the model's own estimates of these three (computed from h).
  3. Delay head overfit with hidden 32 (validation delay loss 1.0 -> 2.4). Hidden 16, dropout 0.3.
  4. With the fixes, allocation-only training reaches train loss 0.56 (A: ~0.57 on validation) by
     epoch 60 and is still falling: the world model CAN learn rationing, but slowly.
- **Run 2 (fixes, up to 300 epochs, patience 50): still no gain** — best epochs 21-28; held-out rationed
  allocation 13.16 vs A 7.36. Delays: world 0.617 log loss vs A 0.627 / floor 0.630 (small gain).
- **Generalisation check (allocation only, 120 epochs, no early stopping): it memorises.**

  | Epoch | Train allocation loss | Validation allocation loss |
  |---|---|---|
  | 3 | 0.99 | 0.94 |
  | 33 | 0.84 | 1.00 |
  | 63 | 0.60 | 1.33 |
  | 118 | 0.32 | 1.52 |

  (1.0 = proportional rule; model A: ~0.57 on validation.) With 3 seeds (543 training weeks), node
  identities and 8 weeks of history, the free-form encoder learns which week it is, not the rationing
  arithmetic (a division of stock by everyone's plans, from log-scaled inputs).
- **Option 1 approved (2026-11-22): a fixed rationing-arithmetic layer in stage 2.** Per made item:
  proportional share, material cover, demand share, capacity cover (the fixed rule on the week's plans,
  available stock and planned capacity; covers capped at 3), as an item condition in stage 2 and next
  to h for the operators (`PHYSICS` in `hgwm/encoder/world.py`, `physics_bank` in
  `hgwm/operators/conditions.py`). The learned feasibility estimates were removed.
- **Run 3 (physics layer, 3 copies), held-out seeds:**

  | | Rule | Floor | World (run 2) | World + physics | Model A |
  |---|---|---|---|---|---|
  | Rationed allocation (units) | 13.17 | 13.02 | 13.16 | 9.77 | 7.36 |
  | Production (units) | 1.37 | 1.33 | 1.37 | 1.35 | 1.32 |
  | Yield (units) | 1.34 | 1.52 | 1.38 | 1.39 | 1.40 |
  | Late-order log loss | 0.659 | 0.630 | 0.617 | 0.627 | 0.627 |

  Best epochs 22–39 (A: ~200): the learned h path still overfits.
- **Ablations (1 copy each), held-out seeds:**

  | | Best epoch | Rationed allocation | Production | Yield | Late-order log loss |
  |---|---|---|---|---|---|
  | No node identity | 36 | 9.75 | 1.34 | 1.38 | 0.633 |
  | Dropout 0.5 on h | 92 | **8.88** | 1.29 | **1.36** | 0.644 |
  | Both | 64 | 9.76 | **1.26** | 1.38 | **0.619** |
  | Model A | ~200 | 7.36 | 1.32 | 1.40 | 0.627 |

  Dropout on h (training only; the fixed arithmetic is never dropped) helps allocation most; node
  identity is not the source of memorising. Gap to A on rationed allocation: ~20%.
- **Next:** dropout on h as default, per-operator dropout (more for allocation, less for delays);
  pre-training (6F.4b); then the comparison (6F.5).

**Decisions (approved as recommended):** DF1 operators read only h + action + exogenous (hand-made
model A is the bar); DF2 the conditioning layer (actions enter message passing after z_t); DF3 3 copies
for diagnostics, 5 for the final comparison.

**Acceptance:** per-operator results vs A and the floor on seeds 3–7; probe and health reports in
`artifacts/diagnostics/encoder_6f/`; what-if test; a recorded verdict. If the world encoder does not beat
A, the diagnostics say which part (information, design, training) is short.

## Phase 6G — History-driven learned operators (use cases that build up over time) `[ ]` — approved 2026-11-23, in progress
**Goal (user, 2026-11-22):** learned operators for patterns that build up over weeks, which a
one-week snapshot cannot show and the world encoder's history (6F) can. Each reads h (+ its own
action / exogenous) and is scored on seeds 3–7 against a simple history rule; trained on seeds 0–2.
Runs after 6F's world encoder matches model A (6F.5).

| # | Use case | Operator: predicts | Labels (`data_large`) | Simple baseline to beat |
|---|---|---|---|---|
| G1 | Supplier risk | per supplier and part, next 4 weeks: share of orders late, mean delay vs quote, share short | `tx_goods_receipts`, `tx_purchase_orders` | trailing 13-week rates |
| G2 | Hidden common causes | the same outlook, scored in sub-supplier episode weeks (S1 → S7 → S4; S3 → S12) | `diagnostics_subtier` (scoring only) | trailing rates of the supplier itself |
| G3 | Demand | per pump, next 1–4 weeks: demand ÷ DP forecast (bias, ramps, tender pulses), as a distribution | `tx_demand`, `tx_forecast_snapshots` | the DP forecast; its trailing bias |
| G4 | Backlog and customers | per pump: share of this week's shortfall that cancels / waits / joins a lump; backlog shipped next 4 weeks | `tx_backlog`, `tx_backlog_opening` | the quarter's average mix |
| G5 | Lines | per made item: make-lead-time stretch (lot completes late); per line: throughput loss from congestion next 4 weeks | `tx_production_orders`, `tx_capacity` | trailing late-lot share; current throughput operator |
| G6 | Planner behaviour | per item: safety-stock boost in force next week; per pump: S&OP priority boost / trim / raise at the next cycle | `tx_safety_stock`, `tx_sop_decisions` | "same as now" |
| G7 | Plan reliability | per item, next 1–4 weeks: actual ÷ plan of record (starts, receipts, output) | `tx_supply_plan` vs actuals | trailing attainment |

**Tasks:**
- 6G.1 Targets and tables for G1–G7 (`hgwm/operators/outlook.py`), at the close of each week, with the
  horizon's later weeks never used as inputs.
- 6G.2 Encoder additions:
  - history features that are still missing: delay vs quote per supplier per week (drift), backlog
    age, lump due weeks, completion delay of lots, plan-vs-actual per item;
  - a learned supplier-to-supplier link (attention over suppliers) so common causes can be found
    without the hidden sub-supplier being in the graph (G2).
- 6G.3 Outlook heads on h (one small head per operator), trained jointly with 6F's operators, each
  loss relative to its baseline.
- 6G.4 Scoring on seeds 3–7: each operator vs its baseline and vs the same model without history
  (z from the snapshot only), so the gain from history is measured directly. G2 is scored on
  episode weeks: does S7's predicted risk rise after S1's problems, before S7's own record moves?
- 6G.5 Viewer: a "risk outlook" panel in the Week view (supplier risk, demand bias, backlog at
  risk, lines, plan reliability) for the selected week.

**Notes:**
- G3 and G6 are outlooks: in the core weekly step demand stays a scenario input and plans stay
  actions. They feed Phase 8 (exogenous generators) and Phase 10 (behaviour prior).
- G5: unplanned breakdowns are random in the generator (no build-up), so no breakdown predictor;
  only stretch and congestion, which do build up.
- G6: the generator's rules are deterministic (+50% for 10 weeks after a stock-out), so this mainly
  checks that the encoder tracks decisions in force; on real data it would learn the planners' habits.

**Decisions (approved 2026-11-23):** DG1 all seven operators; DG2 supplier-to-supplier attention;
DG3 revised: start now, in parallel with 6F (6F's best settings: dropout 0.5 on h).

**Progress (2026-11-23):**
- Built: 6G.1 `hgwm/operators/outlook.py` (17 outlook columns, rules, `horizon_mask`: no training
  label reads a validation week); 6G.2 `hgwm/encoder/outlook_state.py` (items 69 -> 91 inputs:
  attainment, late lots, cancel / lump history, weeks to quarter end, boost weeks left; suppliers
  41 -> 49: delay vs promise) and supplier attention; 6G.3 `hgwm/encoder/outlook_heads.py` (8 heads,
  one per operator group and node type; losses relative to the rule; joined to the 6F loss and to
  early stopping); 6G.4 `scripts/outlook_6g.py` (history vs snapshot variants; vs rule, constant,
  forecast; episode slices). Tests: `tests/encoder/test_outlook.py` (11).
- Finding: the trailing 13-week rule is a weak bar for several columns (a training-mean constant
  beats it for demand bias, attainment, delay), so each operator is judged against the better of
  the two.
- Finding (G2): sub-supplier episodes raise late share only modestly (0.12 -> 0.20 during, 0.28 in
  the 4 weeks after). The G2 slice = windows reaching the follower's affected weeks while its own
  record has seen at most one episode week.
- **Run 1 (1 copy per variant), held-out seeds 3–7**, loss relative to the trailing rule (1.0 = rule):

  | Column | Group | With history | Snapshot only | Constant | Beats best baseline? |
  |---|---|---|---|---|---|
  | late_share | G1 | 0.731 | 0.722 | 0.798 | yes |
  | delay | G1 | 0.742 | 0.777 | 0.851 | yes |
  | short_share | G1 | 0.784 | 0.806 | 0.806 | yes |
  | dem_l1 | G3 | 0.886 | 0.884 | 0.902 | yes (small) |
  | dem_4w | G3 | 0.791 | 0.786 | 0.813 | yes (small) |
  | disp_cancel | G4 | 0.691 | 0.714 | 0.653 | **no** |
  | disp_lump | G4 | 0.706 | 0.688 | 0.766 | yes |
  | bl_cleared | G4 | 0.392 | 0.424 | 0.678 | yes |
  | lot_late | G5 | 0.733 | 0.765 | 0.798 | yes |
  | line_attain | G5 | 0.561 | 0.568 | 0.661 | yes |
  | ss_boost | G6 | 0.579 | 0.504 | 3.096 | yes |
  | sop_raise | G6 | 0.423 | 0.422 | 0.419 | **no** (tie) |
  | sop_trim | G6 | 0.582 | 0.596 | 0.638 | yes |
  | sop_realloc | G6 | 0.637 | 0.667 | 0.605 | **no** |
  | sop_expedite | G6 | 0.469 | 0.464 | 0.502 | yes |
  | sop_overtime | G6 | 0.514 | 0.514 | 0.540 | yes |
  | attain | G7 | 0.539 | 0.525 | 0.600 | yes |

  G2 (follower suppliers before their own record moves, 161 cells, actual late share 0.110): with
  history 0.855, snapshot 0.898, constant 0.817; mean predicted late share 0.074 (history) vs 0.095
  (snapshot): **no sign yet that the model anticipates a follower's episode.** In all episode weeks
  every variant predicts ~0.09-0.11 against an actual 0.196.
  6F operators trained jointly: with history rationed allocation 9.54, production 1.31, delay 0.646;
  snapshot-only 9.33, 1.20, 0.619 (A: 7.36, 1.32, 0.627) — the history inputs still feed memorising.
- **History-signal check** (`scripts/history_signal_check.py`; gradient boosting, same targets / rows
  / seeds; node identity + snapshot + week-k conditions, with vs without the history columns and,
  for suppliers, every supplier's recent late receipts): the history columns change the error by
  less than ±4% on 15 of 17 columns. Only supplier delay gains (+10.6%); backlog cleared loses
  (−14%, overfitting). **Verdict: the generated data holds little history signal beyond the current
  state; the encoder is not the bottleneck.** Side finding: boosting reaches 0.07 on backlog
  cleared (encoder 0.39), so that target is mostly arithmetic on the current backlog the encoder misses.
- **Next:** 3 copies per variant (one copy cannot separate history from snapshot: most gaps are
  < 0.03); then G2 (too few episodes in 3 training seeds: ~15, weak effect) and the viewer panel.

**Acceptance:** each operator beats its baseline on seeds 3–7, and the history version beats the
snapshot-only version on at least G1, G2, G3 and G4; risk outlook panel in the viewer.

## Study S — Ranking unseen policies (bootcamp, Sreedath) `[~]` — E1 done 2026-12-22

Detailed checklist: `Vizuara/docs/EXPERIMENT_TRACKER.md`. Report: `docs/E1_report.pdf` (13 pages).
Fixed for every experiment: 13-week horizon; 30 held-out starts (6 per dataset, seeds 3–7, weeks 31–208);
one cost J on both sides; paired random numbers with the same 4 draws in every copy (`draws: shared`);
recorded demand for E1–E4; one frozen model from E2 on.

**Frozen model** `[x]` — commit `99958dc` (2026-12-22), 438 tests pass (1 skipped).
- HGWM `artifacts/outlook_6g_pretrain_late_only/mlp/snapshot_full` (version a067df8ab97e), features-only
  `artifacts/operators_6f_v31_late_only/mlp/features-only` (998253cc00b5), 5 copies each, seeds 0–2 only.
- Changes since §13.2 (report section 2): supplier-delay head retrained with early = on time; orders open at
  the start get the delay operator; expedites placed before the start move arrival earlier; late in-house
  lots and linked supplier delays (new, learned); customers' shortage rule on both sides; planner on
  predicted paths. Leak test: no true delivery date reaches the models.

**E1 — closed-loop check of the logged policy (P00)** `[x]` (40-policy run moves to E2)
- S.1 `[x]` P00 test: production plans, safety-stock boosts and expedites match the log 100%; order
  mismatches all from actual parts use differing from plan (`artifacts/e1_p00_test/`).
- S.2 `[x]` HGWM, features-only, fixed rule and the floor, closed loop, same and separate draws
  (`artifacts/e1_closed_loop_shared_draws/`, `artifacts/e1_closed_loop/`).
- S.3 `[x]` Report with architecture, training, operator loss and accuracy, results and observations.
- Results (HGWM closed loop, error % weeks 1/4/8/13): stock 11.8/16.4/22.3/28.9, in transit
  8.8/13.6/20.3/25.3, receipts 19.7/31.4/58.1/71.6, production started 13.7/18.3/15.8/21.2, backlog
  18.2/38.8/62.2/59.5. Floor backlog at week 8: 49.9.
- Verdict: HGWM lowest of the three models in 14 of 15 cells from week 4 (small lead over features-only,
  1–9 points, holds with same draws). Stock, in transit and receipts close to the floor; production starts
  4.6 points above it at weeks 1 and 4. **Backlog is the main gap**: 24% too low at week 8 (floor 14%).
  p10–p90 band holds the truth 76% of the time (target 80%).
- S.4 `[!]` Sent to Sreedath? Email drafted 2026-12-23 (report + git commit); confirm when sent.
- S.5 `[!]` Inputs needed from Sreedath: cost J question (report section 6: leave out purchase spend
  and end value, or full profit); confirm lost sale 150%, backlog penalty 5%, overtime 150, stress
  condition; fully learned baseline as 5 copies?
- S.6 `[ ]` Policy CSV (P00 + 39 policies, `docs/policies_e1.csv`): confirm it was sent on 17 Dec.

**Next**
- S.7 `[ ]` E2: all 40 policies (P00 + 39) on both sides (about 10 h overnight, `scripts/e2_rank_policies.py`), then
  Kendall tau with bootstrap interval, value error, regret, rank error against distance, CSV
  (`scripts/e2_score.py`). Due 4 Jan.
- S.8 `[ ]` Stress condition (solar +60% in weeks 2–5, unannounced). Due 4 Jan.
- S.9 `[ ]` E3 warning signal, E4 allocation, demand model, E5 shortages; E2 with the fully learned
  baseline. Due 18 Jan. Paper around 1 Feb (ICLR 2027 workshop).

**Open offers (not approved)**
- Add HGWM error minus the floor with P00's decisions given (`_e1_parts8`) to report 4.1.
- Per-epoch accuracy logging and re-run of the 10 curve trainings.
- Rename "closed loop" to "closed policy" in the report's table headers.
- Delete older run folders in `Vizuara/artifacts/` (rollout_6f_val_oo, _p0.0, _p0.5, rollout_6e_E,
  rollout_6e_subtier).

## Phase 7 — Training `[ ]`
- 7.1 `train/losses.py`, `train/train_operators.py`, `scripts/train_wm.py` — supervised one-step, then scheduled multi-step rollout; temporal splits only.
- 7.2 Baselines: persistence, nominal (coded simulator), features-only.
- 7.3 Encoder size check: latent 16 / 32 / 64 (and HGT vs R-GCN) on the same splits; pick the lowest
  validation operator loss, and check it is stable across the 5 ensemble members.
- 7.4 Overfitting controls (from the Phase 3 diagnostic, 2026-11-20):
  - Train on all 5 seeds and stop early on validation loss; use weight decay and dropout around 0.3.
  - Prefer scale-free targets (started / allocated, good / started, actual − quoted lead time, allocation
    shares) over absolute levels, because validation weeks run at about 1.7× the training volume.
  - Diagnostic (validation MSE of next-week stock, state only):

    | Setup | Validation MSE |
    |---|---|
    | Persistence | 0.755 |
    | Seed 0, best | 0.497 |
    | 5 seeds, best | 0.454 |
    | 5 seeds + weight decay, best | 0.449, held longer |

    The state alone explains only about 25% of next-week stock; week-k inputs (actions, demand,
    capacity) carry the rest, which is why operators get them.
- 7.5 Encoder value check (from Phase 5R, 2026-11-20): at one step, with 20 histories the encoder
  gives about 4% lower allocation error and better late-order ranking in disruption weeks; it ties
  elsewhere and hurts with 5 histories. Compare encoder vs features-only on 4- and 8-week rollouts
  (5 copies each); keep the encoder only if it wins there. **Now decided by Phase 6E (rule DR)**; 7.5 only
  re-checks the kept version after rollout training.
- 7.6 Uncertainty calibration (from Phases 5R and 6): P(late) over-predicts (16% vs 13%), and rollout bands
  cover 16–27% of actual stock against an 80% target. Recalibrate P(late) (e.g. temperature scaling on
  validation) and sample residual noise for production, yield and fill from validation residuals. Target:
  P10–P90 coverage of about 80% in the Phase 6 back-test.
- 7.7 Open orders at the start of a rollout: predict their remaining delay (lead-time operator on the
  order's placement features) instead of assuming the promised week; receipts are the largest rollout
  error (31–37%).
- **Acceptance:** one-step error beats nominal baseline on validation; realised lead time rises in disruption windows.
- Needs: experiment tracking choice (MLflow or W&B).

## Phase 8 — Exogenous generators `[ ]`
- 8.1 `exogenous/generators.py` — demand, prices, freight, supplier availability/OTIF forecasters (seasonal-naive / gradient-boosted, bias-corrected from KPI layer).
- **Acceptance:** H-week forward ξ with calibrated intervals; demand generator recovers seasonality + trend.

## Phase 10 — Behavior prior (before Phase 9) `[ ]`
- 10.1 `behavior/prior.py` — kNN retrieval over encoder vectors / standardised features; rescale actions; provenance ("as done in week 37"); threshold τ → "no precedent".
- **Acceptance:** multimodal candidates with provenance; far states return no precedent.

## Phase 9 — Planner `[ ]`
- 9.1 `planner/envelope.py` — action envelope (bounds, budgets, approved suppliers) + `project()`.
- 9.2 `planner/candidates.py` — precedent + rules + bounded exploration (LHS + CEM), mixed by precedent availability.
- 9.3 `planner/simulate.py` — roll candidates H weeks through ensemble + Monte Carlo.
- 9.4 `planner/rank.py` — cost/service score with uncertainty penalty; Pareto option set (8–12), one per lever.
- **Acceptance:** demand-spike week → ≥ 2 non-dominated options; all inside envelope; no conservation violations.
- **Needs your input:** cost parameters (holding, backlog penalty, expedite, overtime) and business limits (MOQs, max overtime, expedite budget, max plan change/week).

## Phase 11 — Validation & gates `[ ]`
- 11.1 WM metrics: one-step and 4/8-week rollout error, conservation, uncertainty quality.
- 11.2 Offline recommendation evaluation incl. independent check by the nominal simulator.
- 11.3 `scripts/run_pilot.py` wiring gates G1–G5.
- **Acceptance:** gates pass; recommendations beat the behavior prior under the independent check.

## Phase 12 — SLM interface + serving `[ ]`
- 12.1 Fix SLM dataset issues: 28 wrong option-set comparisons; add action-limit parsing, option selection, impact/confidence narration; add SKUs/tool names matching the API; rebalance routing.
- 12.2 `slm/schemas.py`, `parse.py`, `route.py`, `narrate.py` — JSON-schema-constrained decoding; number-faithfulness check.
- 12.3 `scripts/train_slm.py` — Qwen3-1.7B LoRA fine-tune.
- 12.4 `serve/api.py` — FastAPI: NL → parse → plan → simulate → narrate.
- **Acceptance:** parse/route exact-match + slot-F1 on val; narration passes number-faithfulness; end-to-end query returns a narrated option.
- Needs: a GPU (local or cloud) for fine-tuning.

## Phase 13 — Optional / later `[ ]`
- L3 MIP refinement; RL fine-tuning (GRPO) against frozen WM; capability chain (RCA, monitoring, MEIO, buffers/EOQ, multi-cadence); new operators (make flow-time, supplier fill/OTIF, capacity/labour).
- Retrain operators on real client history before any deployment.

---

## Open decisions / inputs needed
1. ~~Approval of the Phase 0 plan~~ (done).
2. Planner cost parameters and business limits (Phase 9).
3. GPU availability for SLM fine-tuning (Phase 12).
4. Experiment tracking: MLflow or W&B (Phase 7).
5. ~~Git~~ — done: `Vizuara/` is the repository (public GitHub); this folder stays the working copy.
6. ~~Operators: MLP only (no trees)~~ — decided 2026-11-20 (Phase 5R): the encoder must train end-to-end;
   this deviates from the guide's "LightGBM at pilot scale".
7. ~~Phase 6E decisions DA1, DA2, DC1, DR~~ — approved as recommended 2026-11-20.
