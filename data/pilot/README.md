# Synthetic Supply-Chain Dataset — Pilot Pump Network

**Yukti AI Consulting · Hybrid Graph World Model pilot**

Deterministic synthetic data (seed = 42). **208 weeks (4 years)** of weekly master
and transactional data for the 7-SKU pump network, with a calendar of embedded
disruptions and a ground-truth event log so model behaviour can be checked against
known causes.

All quantities are illustrative. Money is in nominal currency units; commodity
prices are index-like per-unit figures.

---

## 1. The network

Finished pumps **A** (Standard) and **B** (Premium) are assembled on **Line1**.
Each pump consumes one each of casting **C**, motor **D**, seal kit **E**, impeller
**F**. Castings and impellers are manufactured on **Line2** from steel bar **G**
(2 kg per casting, 1 kg per impeller). Motors (D), seal kits (E) and steel (G) are
bought from suppliers S4, S5, S1. There are 20 suppliers in master data; three feed
this BOM.

```
 G(steel) ─2→ C(casting) ┐
 G(steel) ─1→ F(impeller)┤→ A / B (assembly, Line1) → demand
 D(motor,  buy S4) ───────┤
 E(seal,   buy S5) ───────┘
```

Lead times (weeks): A,B assemble in 1; C make 2 (+1 transfer to assembly); F make 1
(+1 transfer); D buy 5; E buy 2; G buy 4.

Inventory policy is **(s,S) order-up-to**: on-hand + in-transit is topped up each
week to `safety_stock + lead_time × weekly_demand`. Manufactured items C and F carry
a real decoupling buffer (not make-to-order) so an assembly build is not starved
during the make + transfer response time.

---

## 2. Files

### Master data (MDM) — slowly-changing reference
| file | grain | key columns |
|---|---|---|
| `mdm_skus.csv` | one row / SKU | `sku, name, type, stage, make_or_buy, line_or_supplier, lead_time_wk, safety_stock, unit_cost` |
| `mdm_bom.csv` | parent→child edge | `parent_sku, child_sku, qty_per` |
| `mdm_lines.csv` | production line | `line, role, capacity_per_wk` |
| `mdm_suppliers.csv` | supplier (20) | `supplier, supplies_name, supplies_sku, nominal_lt_wk, order_cost` |
| `mdm_inventory_policy.csv` | one row / SKU | `sku, policy, safety_stock, z, service_target` |

### Transactional data — weekly, 208 weeks
| file | grain | key columns | notes |
|---|---|---|---|
| `tx_demand.csv` | week × {A,B} | `forecast, actual` | forecast is biased+noisy vs actual (plan-vs-execution gap) |
| `tx_inventory.csv` | week × SKU | `on_hand, backlog` | backlog is finished-goods only (A,B) |
| `tx_pipeline.csv` | week × SKU | `in_transit_qty` | open POs + WIP not yet landed |
| `tx_production.csv` | week × SKU × line | `plan, actual, yield` | A,B on Line1; C,F on Line2 |
| `tx_purchase_orders.csv` | PO | `week_placed, sku, supplier, qty_ordered, promised_week` | |
| `tx_goods_receipts.csv` | receipt | `week_received, qty_ordered, qty_received, promised_week, actual_week, otif_flag` | `otif_flag=1` iff on-time **and** in-full |
| `tx_capacity.csv` | week × line | `nominal_capacity, used` | |
| `tx_prices.csv` | week × commodity | `price` | steel, copper |
| `tx_freight.csv` | week | `freight_index, fuel_index` | base 100 |
| `tx_supplier_performance.csv` | week × supplier | `availability, otif` | all 20 suppliers |
| `tx_yield.csv` | week × SKU | `yield` | A,B,C,F |
| `events_ground_truth.csv` | event | `week_start, week_end, type, description` | the planted disruptions |

### GNN-ready
| file | grain | columns |
|---|---|---|
| `gnn_nodes.csv` | node | `node_id, node_type, name, stage` — types `ns` (stock), `res` (line), `sup` (supplier), `dem` (demand) |
| `gnn_edges.csv` | edge | `src_node, dst_node, relation, attr_qty` — relations `component_of, consumes, supplies, serves` |
| `gnn_node_week_features.csv` | **node × week** (1,456 rows) | `week, node_id, type, stage, on_hand, backlog, in_transit, forecast, demand_actual, safety_stock, lead_time, unit_cost` |

`gnn_node_week_features.csv` is the main training table: a fixed graph
(`gnn_nodes` + `gnn_edges`) with a feature vector per node that changes each week —
a temporal graph / dynamic-graph sequence.

---

## 3. Embedded events (ground truth)

| weeks | type | what to see in the data |
|---|---|---|
| 40–44 | demand spike | A actual +30% (`tx_demand`) |
| 95–101 | demand spike | A & B +25% |
| 150–156 | demand spike | B +40% |
| 180–184 | demand spike | A & B +20% |
| 60–70 | supply short | S4 motor `availability` → 0.55 (`tx_supplier_performance`); short receipts |
| 120–128 | supply short | S1 steel `availability` → 0.70 |
| 30–40 | unreliable | S5 seal `otif` → 0.60; receipts late/short |
| 130–140 | unreliable | S4 motor `otif` → 0.65 |
| 100–115 | freight surge | `freight_index` +22% |
| 100–110 | fuel spike | `fuel_index` +30% |
| 130–208 | commodity | steel price +15% permanent step (`tx_prices`) |
| 75–90 | commodity | copper price +10% temporary |

Baseline behaviour: **191 of 208 weeks ship to full demand (zero backlog)**; backlog
forms only inside event windows and their recovery tails (max ~139 units), then
clears — demand, lead-time drift, OTIF misses, yield loss and prices all move
together with the planted causes, so the data supports root-cause and
counterfactual work, not just forecasting.

---

## 4. Regenerate

`python3 gen_data.py` → writes all files to this folder. Deterministic; edit the
`EVENTS` calendar or `DEM`/capacity constants to change the scenario.
