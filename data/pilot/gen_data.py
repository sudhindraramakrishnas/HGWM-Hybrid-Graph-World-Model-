# -*- coding: utf-8 -*-
"""
Synthetic MDM + 4 years (208 weeks) of weekly transactional data for the pilot
pump network, with embedded events: demand spikes, supply unavailability,
unreliable supplier shipments (OTIF), freight-cost changes, commodity price rises.
Outputs CSVs + a GNN-ready node-week feature table and edge list.
Deterministic (seeded). Illustrative synthetic data.
"""
import os, math, csv, random

random.seed(42)
OUT = "/mnt/user-data/outputs/dataset"
os.makedirs(OUT, exist_ok=True)
W = 208  # weeks (4 years)

# ---------------------------------------------------------------------------
# MASTER DATA
# ---------------------------------------------------------------------------
# Stocked SKUs we plan/hold (ns nodes)
SKUS = {
    # id : (name, type, stage, make_or_buy, line/supplier, lead_time, safety_stock, unit_cost)
    "A": ("Standard Pump", "finished",  "assembly",      "make", "Line1", 1, 50,  5000),
    "B": ("Premium Pump",  "finished",  "assembly",      "make", "Line1", 1, 25,  7000),
    "C": ("Casting",       "component", "manufacturing", "make", "Line2", 2, 130, 900),
    "D": ("Motor",         "component", "buy",           "buy",  "S4",    5, 165, 1500),
    "E": ("Seal kit",      "component", "buy",           "buy",  "S5",    2, 105, 300),
    "F": ("Impeller",      "component", "manufacturing", "make", "Line2", 1, 105, 600),
    "G": ("Steel bar",     "raw",       "supplier",      "buy",  "S1",    4, 440, 80),
}
MFG_TRANSFER = 1  # weeks, manufacturing -> assembly

# BOM: parent requires qty of child
BOM = [
    ("A","C",1),("A","D",1),("A","E",1),("A","F",1),
    ("B","C",1),("B","D",1),("B","E",1),("B","F",1),
    ("C","G",2),   # casting uses 2 steel
    ("F","G",1),   # impeller uses 1 steel
]
LINES = {"Line1":("Assembly",180),"Line2":("Manufacturing",220)}
SUPPLIERS = {
    "S1":("Steel","G",4,2000),"S2":("Copper","-",3,1500),"S3":("Bearings","-",6,1800),
    "S4":("Motor","D",5,2000),"S5":("Seal kit","E",2,1200),"S6":("Gaskets","-",2,1000),
}
for i in range(7,21): SUPPLIERS["S%d"%i]=("Misc part %d"%i,"-",random.choice([2,3,4]),1500)

DEM = {"A":80,"B":40}  # base weekly demand

# ---------------------------------------------------------------------------
# EVENT CALENDAR (ground truth) - the embedded disruptions
# ---------------------------------------------------------------------------
EVENTS = []
def ev(w0,w1,kind,desc): EVENTS.append((w0,w1,kind,desc))
# demand spikes
ev(40,44,"demand_spike","A +30% (promotion)")
ev(95,101,"demand_spike","A & B +25% (new contract)")
ev(150,156,"demand_spike","B +40% (seasonal surge)")
ev(180,184,"demand_spike","A & B +20%")
# supply unavailability
ev(60,70,"supply_short","S4 motor availability -> 55%")
ev(120,128,"supply_short","S1 steel availability -> 70%")
# unreliable shipments (elevated OTIF misses)
ev(30,40,"unreliable","S5 seal shipments unreliable (OTIF ~60%)")
ev(130,140,"unreliable","S4 motor shipments unreliable (OTIF ~65%)")
# freight / fuel
ev(100,115,"freight_surge","Freight +22% (carrier capacity tight)")
ev(100,110,"fuel_spike","Fuel +30%")
# commodity prices
ev(130,208,"commodity","Steel price +15% (permanent step)")
ev(75,90,"commodity","Copper price +10% (temporary)")

def in_ev(w,kind):
    return [d for (a,b,k,d) in EVENTS if k==kind and a<=w<=b]

# ---------------------------------------------------------------------------
# EXOGENOUS TIME SERIES
# ---------------------------------------------------------------------------
def demand_actual(sku,w):
    base = DEM[sku]
    trend = 1 + 0.0006*w                      # slow growth (~+12% over 4 yrs)
    seas = 1 + 0.12*math.sin(2*math.pi*(w%52)/52.0)   # yearly seasonality
    mult = 1.0
    for a,b,k,d in EVENTS:
        if k=="demand_spike" and a<=w<=b:
            if sku=="A" and ("A" in d): mult *= (1.30 if "+30" in d else (1.25 if "+25" in d else 1.20))
            if sku=="B" and ("B" in d): mult *= (1.40 if "+40" in d else (1.25 if "+25" in d else 1.20))
    noise = random.gauss(1.0,0.08)
    return max(0,int(round(base*trend*seas*mult*noise)))

def demand_forecast(sku,w,actual):
    # forecast made ahead of time: biased + noisy (so plan vs actual exists)
    bias = 0.97 if sku=="A" else 1.03         # A under-forecast, B over-forecast (systematic bias)
    return max(0,int(round(actual*bias*random.gauss(1.0,0.06))))

def supplier_availability(sup,w):
    a = 1.0
    for x,y,k,d in EVENTS:
        if k=="supply_short" and x<=w<=y:
            if sup=="S4" and "S4" in d: a=min(a,0.55)
            if sup=="S1" and "S1" in d: a=min(a,0.70)
    return a

def supplier_otif(sup,w):
    base = 0.90
    for x,y,k,d in EVENTS:
        if k=="unreliable" and x<=y and x<=w<=y:
            if sup in d: base = 0.60 if sup=="S5" else 0.65
    return base

def lead_time_realized(sup,nominal,w):
    lt = nominal
    if random.random() > supplier_otif(sup,w): lt += random.choice([1,1,2])   # late
    # freight/congestion adds delay
    if in_ev(w,"freight_surge"): lt += random.choice([0,1])
    return lt

def yield_mult(sku,w):
    if sku in ("A","B","C","F"):
        return min(1.0, random.gauss(0.975,0.02))
    return 1.0

def steel_price(w):
    p = 80*(1+0.001*w)
    if in_ev(w,"commodity") and any("Steel" in d for d in in_ev(w,"commodity")): p*=1.15
    return round(p*random.gauss(1.0,0.01),2)

def copper_price(w):
    p = 600*(1+0.0008*w)
    if any("Copper" in d for d in in_ev(w,"commodity")): p*=1.10
    return round(p*random.gauss(1.0,0.01),2)

def freight_index(w):
    f = 100*(1+0.0005*w)
    if in_ev(w,"freight_surge"): f*=1.22
    if in_ev(w,"fuel_spike"): f*=1.08
    return round(f*random.gauss(1.0,0.015),1)

def fuel_index(w):
    f = 100*(1+0.0006*w)
    if in_ev(w,"fuel_spike"): f*=1.30
    return round(f*random.gauss(1.0,0.02),1)

# ---------------------------------------------------------------------------
# WEEKLY SIMULATION (produce-to-cover policy, consistent flow)
# ---------------------------------------------------------------------------
STOCK = list(SKUS.keys())
on_hand = {s: SKUS[s][6] for s in STOCK}           # start at safety stock
on_hand["A"]=120; on_hand["B"]=50
backlog = {s:0 for s in STOCK}
pipeline = {s:[] for s in STOCK}                   # list of (arrival_week, qty)
# seed pipeline so early weeks are covered (effective LT incl. transfer for made comps)
rate = DEM["A"]+DEM["B"]                            # ~ weekly component consumption
for s in STOCK:
    if s in ("A","B"): continue                    # finished goods carry no inbound pipeline
    eff_lt = SKUS[s][5] + (MFG_TRANSFER if s in ("C","F") else 0)
    for k in range(1, eff_lt+1):
        pipeline[s].append((k, rate))

rows = {k:[] for k in ["demand","inventory","pipeline","production","purchase_orders",
        "receipts","capacity","prices","freight","supplier_perf","yield","node_week"]}

# effective replenishment lead time (weeks) per SKU: assembly 1, made comps make+transfer, bought = LT
EFF_LT = {"A":1,"B":1,"C":SKUS["C"][5]+MFG_TRANSFER,"D":5,"E":2,"F":SKUS["F"][5]+MFG_TRANSFER,"G":4}

def cover_target(s, per_week):
    # order-up-to S = safety stock + (replenishment lead time) x per-week draw   [(s,S) policy]
    return SKUS[s][6] + max(1,EFF_LT[s])*per_week

for w in range(1, W+1):
    # 1. demand
    dA, dB = demand_actual("A",w), demand_actual("B",w)
    fA, fB = demand_forecast("A",w,dA), demand_forecast("B",w,dB)
    dem_units = {"A":dA,"B":dB}
    fc = {"A":fA,"B":fB}
    rows["demand"].append([w,"A",fA,dA]); rows["demand"].append([w,"B",fB,dB])

    # 2. arrivals this week (from pipeline)
    arrivals = {s:0 for s in STOCK}
    for s in STOCK:
        keep=[]
        for (aw,q) in pipeline[s]:
            if aw==w: arrivals[s]+=q
            elif aw>w: keep.append((aw,q))
        pipeline[s]=keep
        on_hand[s]+=arrivals[s]

    # 3. pump build plan (produce-to-cover), limited by Line1 capacity + component availability
    plan={}
    for s in ("A","B"):
        tgt=cover_target(s,fc[s])
        plan[s]=max(0, tgt - (on_hand[s]) + backlog[s])
    cap1=LINES["Line1"][1]
    if plan["A"]+plan["B"]>cap1:
        sc=cap1/max(1,plan["A"]+plan["B"]); plan["A"]=int(plan["A"]*sc); plan["B"]=int(plan["B"]*sc)
    # component availability caps assembly
    need_comp={c:0 for c in ("C","D","E","F")}
    for p in ("A","B"):
        for (par,ch,q) in BOM:
            if par==p and ch in need_comp: need_comp[ch]+=plan[p]*q
    build_cap=min([ (on_hand[c]//1 if need_comp[c]==0 else on_hand[c]/max(1,need_comp[c])) for c in need_comp])
    build_cap=min(1.0, build_cap) if any(need_comp.values()) else 1.0
    for p in ("A","B"): plan[p]=int(plan[p]*build_cap)

    # 4. produce pumps (yield), consume components, ADD finished goods to inventory
    made={}
    for p in ("A","B"):
        y=yield_mult(p,w); made[p]=int(plan[p]*y)
        rows["production"].append([w,p,"Line1",plan[p],made[p],round(y,3)])
        for (par,ch,q) in BOM:
            if par==p: on_hand[ch]=max(0,on_hand[ch]-made[p]*q)
        on_hand[p]+=made[p]                        # finished pumps enter stock this week
    starts=made["A"]+made["B"]   # pumps started this week (approx = built)

    # 5. manufacture components C,F (produce-to-cover) on Line2, consume steel.
    #    Output is released after make lead time + 1-week transfer to assembly stock.
    comp_rate = fA + fB                            # steady planned pump rate drives component need
    for c in ("C","F"):
        in_wip=sum(q for aw,q in pipeline[c])      # already-started batches not yet landed
        tgt=cover_target(c, comp_rate)
        pl=max(0, tgt-(on_hand[c])-in_wip+backlog[c])
        cap2=LINES["Line2"][1]; pl=min(pl,cap2)
        y=yield_mult(c,w); mc=int(pl*y)
        if mc>0:
            arrive=w + SKUS[c][5] + MFG_TRANSFER     # make LT + transfer
            pipeline[c].append((arrive, mc))
            for (par,ch,q) in BOM:                   # consume steel at build start
                if par==c: on_hand[ch]=max(0,on_hand[ch]-mc*q)
        rows["production"].append([w,c,"Line2",pl,mc,round(y,3)])

    # 6. place purchase orders for bought items D,E,G (produce-to-cover -> order)
    for s in ("D","E","G"):
        sup=SKUS[s][4]; lt=SKUS[s][5]
        usage = comp_rate if s in ("D","E") else int(comp_rate*2+comp_rate)  # steady draw (G: 2/casting+1/impeller)
        tgt = SKUS[s][6] + lt*max(1,usage)
        pos = sum(q for _,q in pipeline[s])
        order=max(0, tgt - on_hand[s] - pos)
        if order>0:
            lt_real=lead_time_realized(sup,lt,w)
            # supplier availability + OTIF reduce what is actually RECEIVED (not what we order)
            avail=supplier_availability(sup,w)
            recv_q=int(order*avail) if avail<1 else order
            if random.random()>supplier_otif(sup,w): recv_q=int(recv_q*random.uniform(0.6,0.9))
            pipeline[s].append((w+lt_real, recv_q))
            rows["purchase_orders"].append([w,s,sup,order,w+lt])
            rows["receipts"].append([w+lt_real,s,sup,order,recv_q,w+lt,w+lt_real,
                                     1 if (lt_real<=lt and recv_q>=order) else 0])

    # 7. ship to demand, update inventory/backlog
    for p in ("A","B"):
        want=dem_units[p]+backlog[p]; ship=min(on_hand[p],want)
        on_hand[p]-=ship; backlog[p]=want-ship
        rows["inventory"].append([w,p,on_hand[p],backlog[p]])
    for c in ("C","D","E","F","G"):
        rows["inventory"].append([w,c,on_hand[c],backlog[c]])
    for s in STOCK:
        rows["pipeline"].append([w,s,sum(q for _,q in pipeline[s])])

    # 8. capacity, prices, freight, supplier perf
    rows["capacity"].append([w,"Line1",cap1,made["A"]+made["B"]])
    rows["capacity"].append([w,"Line2",LINES["Line2"][1],0])
    rows["prices"].append([w,"steel",steel_price(w)]); rows["prices"].append([w,"copper",copper_price(w)])
    rows["freight"].append([w,"all_lanes",freight_index(w),fuel_index(w)])
    for sup in SUPPLIERS:
        rows["supplier_perf"].append([w,sup,round(supplier_availability(sup,w),2),round(supplier_otif(sup,w),2)])
    for s in ("A","B","C","F"): rows["yield"].append([w,s,round(yield_mult(s,w),3)])

    # 9. GNN node-week feature table (one row per stocked node per week)
    for s in STOCK:
        nm,typ,stage,mb,res,lt,ss,uc=SKUS[s]
        rows["node_week"].append([w, "ns_"+s, typ, stage,
            on_hand[s], backlog[s], sum(q for _,q in pipeline[s]),
            fc.get(s,""), dem_units.get(s,""), ss, lt, uc])

# ---------------------------------------------------------------------------
# WRITERS
# ---------------------------------------------------------------------------
def write(name, header, data):
    with open(os.path.join(OUT,name),"w",newline="") as f:
        wtr=csv.writer(f); wtr.writerow(header); wtr.writerows(data)

# ---- MDM ----
write("mdm_skus.csv",["sku","name","type","stage","make_or_buy","line_or_supplier","lead_time_wk","safety_stock","unit_cost"],
      [[s,*SKUS[s]] for s in SKUS])
write("mdm_bom.csv",["parent_sku","child_sku","qty_per"],[list(b) for b in BOM])
write("mdm_lines.csv",["line","role","capacity_per_wk"],[[k,v[0],v[1]] for k,v in LINES.items()])
write("mdm_suppliers.csv",["supplier","supplies_name","supplies_sku","nominal_lt_wk","order_cost"],
      [[k,v[0],v[1],v[2],v[3]] for k,v in SUPPLIERS.items()])
write("mdm_inventory_policy.csv",["sku","policy","safety_stock","z","service_target"],
      [[s,("Make-to-stock (s,S)" if SKUS[s][3]=="make" and SKUS[s][2]=="assembly"
           else ("Make-to-stock buffer (s,S)" if SKUS[s][3]=="make" else "Min-max (s,S)")),
         SKUS[s][6],2.05,0.98] for s in SKUS])

# ---- Transactional ----
write("tx_demand.csv",["week","sku","forecast","actual"],rows["demand"])
write("tx_inventory.csv",["week","sku","on_hand","backlog"],rows["inventory"])
write("tx_pipeline.csv",["week","sku","in_transit_qty"],rows["pipeline"])
write("tx_production.csv",["week","sku","line","plan","actual","yield"],rows["production"])
write("tx_purchase_orders.csv",["week_placed","sku","supplier","qty_ordered","promised_week"],rows["purchase_orders"])
write("tx_goods_receipts.csv",["week_received","sku","supplier","qty_ordered","qty_received","promised_week","actual_week","otif_flag"],rows["receipts"])
write("tx_capacity.csv",["week","line","nominal_capacity","used"],rows["capacity"])
write("tx_prices.csv",["week","commodity","price"],rows["prices"])
write("tx_freight.csv",["week","scope","freight_index","fuel_index"],rows["freight"])
write("tx_supplier_performance.csv",["week","supplier","availability","otif"],rows["supplier_perf"])
write("tx_yield.csv",["week","sku","yield"],rows["yield"])
write("events_ground_truth.csv",["week_start","week_end","type","description"],[list(e) for e in EVENTS])

# ---- GNN-ready ----
# nodes
node_rows=[]
for s in SKUS: node_rows.append(["ns_"+s,"ns",SKUS[s][0],SKUS[s][2]])
for l in LINES: node_rows.append(["res_"+l,"res",LINES[l][0],"resource"])
for s in ("S1","S4","S5"): node_rows.append(["sup_"+s,"sup",SUPPLIERS[s][0],"supplier"])
for d in ("A","B"): node_rows.append(["dem_"+d,"dem","Demand "+d,"demand"])
write("gnn_nodes.csv",["node_id","node_type","name","stage"],node_rows)
# edges
edge_rows=[]
for p,c,q in BOM: edge_rows.append(["ns_"+c,"ns_"+p,"component_of",q])
edge_rows += [["ns_A","res_Line1","consumes",1],["ns_B","res_Line1","consumes",1],
              ["ns_C","res_Line2","consumes",1],["ns_F","res_Line2","consumes",1]]
edge_rows += [["sup_S1","ns_G","supplies",1],["sup_S4","ns_D","supplies",1],["sup_S5","ns_E","supplies",1]]
edge_rows += [["ns_A","dem_A","serves",1],["ns_B","dem_B","serves",1]]
write("gnn_edges.csv",["src_node","dst_node","relation","attr_qty"],edge_rows)
# node-week features (the training table)
write("gnn_node_week_features.csv",
      ["week","node_id","type","stage","on_hand","backlog","in_transit","forecast","demand_actual","safety_stock","lead_time","unit_cost"],
      rows["node_week"])

print("MDM files:", len([f for f in os.listdir(OUT) if f.startswith('mdm')]))
print("TX files:", len([f for f in os.listdir(OUT) if f.startswith('tx')]))
print("GNN files:", len([f for f in os.listdir(OUT) if f.startswith('gnn')]))
print("weeks:", W, "| node-week rows:", len(rows["node_week"]), "| receipts:", len(rows["receipts"]))
