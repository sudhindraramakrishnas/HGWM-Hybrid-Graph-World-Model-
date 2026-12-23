# Experiment tracker: ranking unseen policies with HGWM

Based on Sreedath's tracking document. Tick items off here as they are done. **Send** marks what gets
posted on the portal. *Prep* marks work that is not in his list but has to be done first.

**Question:** a world model trained only on history logged under one planning policy is used to rank other
ordering, expediting and allocation policies. Does its ranking match the true system, how does it degrade
away from past practice, and does copy disagreement warn before it breaks?

## Overview

| Due | Work | Owner | Status |
|---|---|---|---|
| 17 Dec | Policy list: `docs/policies_e1.csv` (P00 + 39 policies) | Sudhi | Done (confirm it was sent) |
| 21 Dec | E1: closed-loop policies and check | Sudhi | Done 22 Dec, report ready to send (other 39 policies run with E2) |
| 22 Dec | Five model copies trained, one version frozen (*prep*) | Sudhi | Done (commit below) |
| 4 Jan | E2: ranking, first table | Sudhi | In progress (code done, model frozen; run next, about 10 h) |
| 4 Jan | Stress condition | Sudhi | In progress (code done, not run) |
| 11 Jan | Fully learned baseline delivered | Sreedath's team | Waiting |
| 18 Jan | E3: warning signal | Sudhi | Not started |
| 18 Jan | E4: allocation, learned vs fixed | Sudhi | Not started |
| 18 Jan | Demand model, tested on its own (*prep* for E5) | Sudhi | Not started |
| 18 Jan | E5: shortages | Sudhi | Not started |
| 18 Jan | E2 with the fully learned model added | Sudhi | Not started |
| 1 Feb | Paper and code release | Together | Not started |

Status values: Not started, In progress, Sent, Done, Waiting.

## Fixed for every experiment

- Horizon: 13 weeks.
- Start weeks: held out, from datasets 3 to 7.
- Cost: one function J, the same on the generator and model sides (`src/hgwm/policy/cost.py`): holding,
  ordering, expediting, overtime, backlog penalty, lost sales. Left out: purchase spend and the
  end-of-horizon value of stock and open orders (open question, E1 report section 6).
  - Backlog penalty: 5% of unit value per unit-week, checked at 2% and 10%. *To confirm with Sreedath.*
  - Lost sale: 150% of unit value per cancelled unit (above unit cost). *To confirm with Sreedath.*
  - Overtime: 150 per overtime unit (generator setting). *To confirm with Sreedath.*
- Stress condition: solar pumps' demand +60% in weeks 2 to 5 of the horizon, not announced (forecasts
  unchanged). *To confirm with Sreedath.* All settings: `config/policy_eval.yaml`.
- Random numbers: paired, so every policy faces the same demand, delays and events; the same 4 draws in
  every model copy (`draws: shared`).
- Demand: the actual recorded demand on both sides for E1 to E4, so any gap is the world model's own error and
  not a forecast error. Policies only ever see the forecast. E5 uses the demand model.
- Model: one frozen version from E2 onward. Name the commit in every table.
- Training data: datasets 0 to 2 only. Test weeks 222 to 260 stay untouched.

**Frozen model commit:** `99958dc` (22 Dec 2026): HGWM a067df8ab97e, features-only 998253cc00b5, 5 copies each.

---

## By 17 December: policy list

- [x] Keep a copy of the tracking list in `docs/`
- [x] Define about 40 policies over (`docs/policies_e1.csv`: P00 + 39 policies):
  - safety stock, 0.5 to 2 times today's
  - order size, 0.5 to 2 times EOQ
  - review every 1, 2 or 4 weeks
  - expedite trigger, 0 to 3 weeks of cover
  - allocation rule: logged priority, proportional, tenders first, oldest backlog first
- [ ] **Send:** the policy list as a CSV, one row per policy with its settings (file ready; confirm it was sent)

## 15 to 21 December: E1, closed-loop policies

- [x] *Prep:* write the policies as functions: the policy settings drive the generator's own planning rules
  (`src/hgwm/datagen/policy_rules.py`); both sides use the same rules
- [x] *Prep:* add the allocation rule to the weekly actions: a fixed rule gives each plan's granted share
  (`WeekActions.granted`); with the logged rule HGWM keeps its learned head
- [x] *Prep:* make the generator's planner replaceable from the start week onward: one logged run saves the
  state at each start week, then 13 policy weeks (`src/hgwm/datagen/policy_run.py`)
- [x] *Prep:* model-side production planning: the generator's planner runs on each predicted path and feeds
  the model its own plan of record (`src/hgwm/policy/planner.py`). Monthly S&OP decisions are copied from the
  logged run, the same for every policy
- [x] *Prep:* write J once and use it on both sides (`src/hgwm/policy/cost.py`); backlog penalty proposed above
- [x] *Prep:* fix customer behaviour after a shortage: the model now uses the generator's rule (wait, lump or
  cancel) with the same random draws and each path's own shortage memory
- [x] Checks (`tests/policy/`): the generator is unchanged without a policy (files byte-identical); from the
  same start both sides decide the same first-week orders and plans; on the true state the planner's plan
  inputs equal the logged training inputs
- [x] Run the logged policy (P00) weekly on the **predicted** state (HGWM, features-only, fixed rule) and on
  the **true** state in the generator (`scripts/e1_closed_loop_check.py`)
- [ ] Run the other 39 policies on both sides: the same run as E2, after the freeze (`scripts/e2_rank_policies.py`)
- [x] Checks added for E1: the P00 test (the policy code reproduces the logged decisions,
  `artifacts/e1_p00_test/`); same vs separate draws (`artifacts/e1_draws_test/`); leak test, no true delivery
  date reaches the models (`tests/operators/test_no_future_deliveries.py`)
- [x] Operator and rollout changes found by the check, fitted on datasets 0 to 2 only (E1 report section 2):
  supplier-delay head retrained with early = on time; orders open at the start get the delay operator;
  expedites placed before the start move arrival earlier; late in-house lots and linked supplier delays
- [ ] **Send:** closed-loop check: the logged policy run closed loop, its errors next to the section 13.2 errors
  (`docs/E1_report.pdf`, results in `artifacts/e1_closed_loop_shared_draws/`). Report ready, email drafted.
- [ ] Questions for Sreedath, sent with the report: cost J (report section 6: leave out purchase spend and
  end value, or full profit with sales revenue); confirm lost sale, backlog penalty, overtime and the stress
  condition (section 5); could the fully learned baseline come as 5 copies?

E1 result (HGWM closed loop, same draws, error % at weeks 1 / 4 / 8 / 13; floor = the generator with fresh luck):

| Quantity | HGWM | Features-only | Fixed rule | Floor |
|---|---|---|---|---|
| Stock | 11.8 / 16.4 / 22.3 / 28.9 | 12.6 / 17.2 / 23.6 / 32.2 | 12.5 / 19.4 / 24.9 / 29.4 | 11.3 / 14.9 / 22.0 / 26.3 |
| In transit | 8.8 / 13.6 / 20.3 / 25.3 | 8.6 / 13.8 / 21.7 / 27.0 | 8.1 / 15.6 / 21.5 / 26.5 | 7.7 / 13.0 / 20.7 / 23.5 |
| Receipts | 19.7 / 31.4 / 58.1 / 71.6 | 21.8 / 35.0 / 64.3 / 80.7 | 20.7 / 35.8 / 64.9 / 75.3 | 20.9 / 37.3 / 58.3 / 68.1 |
| Production started | 13.7 / 18.3 / 15.8 / 21.2 | 11.2 / 19.1 / 17.3 / 23.7 | 13.6 / 20.5 / 16.2 / 23.2 | 9.1 / 13.7 / 15.6 / 18.5 |
| Backlog | 18.2 / 38.8 / 62.2 / 59.5 | 18.3 / 41.4 / 60.9 / 63.4 | 17.8 / 43.2 / 76.5 / 79.5 | 30.5 / 33.3 / 49.9 / 69.3 |

Source: `artifacts/e1_closed_loop_shared_draws/closed_loop_table.csv`. HGWM is lowest of the three models in 14
of 15 cells from week 4 (lead over features-only 1 to 9 points, with same draws). Stock, in transit and
receipts are close to the floor; backlog is the main gap (24% too low at week 8, floor 14%).

## Before 22 December: freeze the model (*prep*)

- [x] Train 2 more copies of the current world model (3 exist, the plan uses 5)
- [x] Freeze one version and record its commit above
- [x] Log each copy's cost per policy (needed for E3): `costs.csv` has one row per path; copy = path // paths
- [x] Log the state and action features (needed for the E2 distance measure): cover, order size, open orders
  and expedite per part and week (`src/hgwm/datagen/decisions.py`)

## 22 December to 4 January: E2, ranking

- [ ] True cost for every policy and start week (generator)
- [ ] Model cost for every policy and start week: HGWM
- [ ] Model cost for every policy and start week: features-only
- [ ] Model cost for every policy and start week: fixed-rule simulator
- [ ] **Send:** table with
  - Kendall tau, with a bootstrap 95% interval over start weeks
  - value error (model cost against true cost)
  - regret of the top pick
- [ ] **Send:** plot of rank error against distance from past practice
- [ ] **Send:** CSV, one row per policy and start week: true cost, model cost per copy, distance
- Code: `scripts/e2_rank_policies.py` (runs), `scripts/e2_score.py` (tau with bootstrap interval, value error,
  regret, rank error against distance, backlog-rate checks). Start weeks: 6 per dataset, 30 in all, weeks 31
  to 208. Distance: nearest logged decision of datasets 0 to 2, on standardised decision features.
- Estimated run time with 5 copies x 4 paths: about 6 h for HGWM, 3 h features-only, under 1 h fixed rule and
  generator (both conditions). Can run as parallel jobs, one per dataset.

## By 4 January: stress condition

- [ ] Run E2 again with a large solar tender landing early in the horizon
- [ ] **Send:** the same table as E2, side by side with the normal weeks

## By 11 January: fully learned baseline (Sreedath's team)

- [ ] *Prep:* agree the model's inputs and outputs with the team, and add the place to plug it in
- [ ] Baseline received
- [ ] Their rerun of one E2 table matches ours

## 5 to 18 January: E3, the warning signal

- [ ] **Send:** rank correlation between copy disagreement and true error
- [ ] **Send:** AUROC for flagging the worst 20 percent of policies

## 5 to 18 January: E4, allocation

- [ ] Run the allocation policies with the learned head, given the rule
- [ ] Run the allocation policies with the rule as fixed arithmetic
- [ ] **Send:** the E2 table for the allocation policies, both ways
- [ ] State in the write-up that the generator itself rations by rule

## Before E5: demand model (*prep*)

Tested on its own against actual demand, separately from the world model.

- [ ] Build the demand model
  - a separate small model, not a head on the GNN (demand does not depend on our stock or orders)
  - inputs: forecast, weeks ahead, recent forecast errors, season, announced events, pump type
  - output: bias correction and spread
  - trained on datasets 0 to 2 only
  - accepted if it beats the simple past-error-ratio method on datasets 3 to 7, with about 80% of actual
    demand inside its P10 to P90 band
- [ ] Let each simulated path carry its own demand (today all paths share one)
- [ ] Use the forecast made at the start week for the whole horizon (today each week gets a newer one)

## 5 to 18 January: E5, shortages

- [ ] Give MRP and our model the same forecast, made at the start week
- [ ] Choose the three policies to run beside the logged policy
- [ ] Share of paths in which each part is short in weeks 4 to 6
- [ ] MRP netting on quoted lead times, as the comparison
- [ ] **Send:** AUROC and precision on the top 10 parts, next to MRP

## By 18 January: E2 completed

- [ ] **Send:** E2 with the fully learned model added
- [ ] If time allows: E2 on the 7-item network

## 19 January to 1 February: writing

- [ ] Write the paper together
- [ ] Every figure comes from a CSV in the repository, with the script that made it
- [ ] Code release
- [ ] Submit (ICLR 2027 workshop, around 1 February)

---

## Fallbacks

| If | Then |
|---|---|
| 13-week rollouts drift too far | Rank on 8 weeks |
| The ranking never breaks | Push the policies further: safety stock at 0.25 and 3 times, review every 8 weeks |

## Results log

Post each table on the portal with one line on what surprised you, then record it here.

| Date sent | Experiment | Model commit | File | What surprised us |
|---|---|---|---|---|
| *(to send)* | E1: closed-loop check of P00 | `99958dc` | `docs/E1_report.pdf`, `artifacts/e1_closed_loop_shared_draws/closed_loop_table.csv` | Backlog is the one clear gap (62% vs the floor's 50% at week 8): the model predicts too little backlog. With separate draws features-only beats HGWM at week 13, so the draws setting can flip the ranking. |
