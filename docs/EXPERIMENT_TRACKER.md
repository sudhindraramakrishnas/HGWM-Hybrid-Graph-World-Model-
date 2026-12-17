# Experiment tracker: ranking unseen policies with HGWM

Based on Sreedath's tracking document. Tick items off here as they are done. **Send** marks what gets
posted on the portal. *Prep* marks work that is not in his list but has to be done first.

**Question:** a world model trained only on history logged under one planning policy is used to rank other
ordering, expediting and allocation policies. Does its ranking match the true system, how does it degrade
away from past practice, and does copy disagreement warn before it breaks?

## Overview

| Due | Work | Owner | Status |
|---|---|---|---|
| 17 Dec | Policy list: `docs/policies_e1.xlsx` | Sudhi | In progress (draft for review) |
| 21 Dec | E1: closed-loop policies and check | Sudhi | Not started |
| 22 Dec | Five model copies trained, one version frozen (*prep*) | Sudhi | Not started |
| 4 Jan | E2: ranking, first table | Sudhi | Not started |
| 4 Jan | Stress condition | Sudhi | Not started |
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
- Cost: one function J (white paper, section 4), the same on the generator and model sides.
- Random numbers: paired, so every policy faces the same demand, delays and events.
- Demand: the actual recorded demand on both sides for E1 to E4, so any gap is the world model's own error and
  not a forecast error. Policies only ever see the forecast. E5 uses the demand model.
- Model: one frozen version from E2 onward. Name the commit in every table.
- Training data: datasets 0 to 2 only. Test weeks 222 to 260 stay untouched.

**Frozen model commit:** _to be filled in before E2_

---

## By 17 December: policy list

- [x] Keep a copy of the tracking list in `docs/`
- [ ] Define about 40 policies over:
  - safety stock, 0.5 to 2 times today's
  - order size, 0.5 to 2 times EOQ
  - review every 1, 2 or 4 weeks
  - expedite trigger, 0 to 3 weeks of cover
  - allocation rule: logged priority, proportional, tenders first, oldest backlog first
- [ ] **Send:** the policy list as a CSV, one row per policy with its settings

## 15 to 21 December: E1, closed-loop policies

- [ ] *Prep:* write the policies as functions: week's state in; orders, expedites and allocation rule out
- [ ] *Prep:* add the allocation rule to the weekly actions (today the learned head decides it)
- [ ] *Prep:* make the generator's planner replaceable from the start week onward
- [ ] *Prep:* write J once and use it on both sides; choose and record the backlog penalty
- [ ] *Prep:* fix customer behaviour after a shortage. Today the model takes it from history and assumes every
  customer waits if history had no shortage that week. Use the generator's rule (wait, lump or cancel) with
  the same random draws, so lean policies are costed correctly
- [ ] Run each policy weekly on the **predicted** state in HGWM
- [ ] Run each policy weekly on the **true** state in the generator
- [ ] **Send:** closed-loop check: the logged policy run closed loop, its errors next to the section 13.2 errors

## Before 22 December: freeze the model (*prep*)

- [ ] Train 2 more copies of the current world model (3 exist, the plan uses 5)
- [ ] Freeze one version and record its commit above
- [ ] Log each copy's cost per policy (needed for E3)
- [ ] Log the state and action features (needed for the E2 distance measure)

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
| | | | | |
