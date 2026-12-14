"""Phase 6F.7: the generator's answer to a scenario (ground truth) and the checks around it.

build_scenario_dataset   re-run the seed with the scenario's events added; write the tables to
                         <root>/<data_dir>/seed_k and the graph tensors to
                         <root>/artifacts/<data_dir>/graph/seed_k (the layout HistoryWorld.load reads)
start_differences        what the model sees at the start week, base vs scenario (must be empty)
seed_calendar            the seed's own events (to pick start weeks clear of related events)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from hgwm.data.etl import build_panels
from hgwm.data.loader import load_dataset
from hgwm.datagen.calendar import Timeline
from hgwm.datagen.events import Event, calendar_for_seed
from hgwm.datagen.generate import generate_seed, rng_streams
from hgwm.datagen.writers import write_tables
from hgwm.graph.build_graph import build_static_graph
from hgwm.graph.snapshots import build_graph_tensors, save_graph_tensors
from hgwm.scenarios.spec import Scenario

SCENARIO_FILE = "scenario.json"


def scenario_paths(root: Path, data_dir: str, seed: int) -> tuple[Path, Path]:
    name = f"seed_{seed}"
    return root / data_dir / name, root / "artifacts" / data_dir / "graph" / name


def build_scenario_dataset(root: Path, data_dir: str, cfg, calib, schema, seed: int, scenario: Scenario,
                           overwrite: bool = False) -> bool:
    """Generate + ETL one scenario seed. Returns False when a matching copy already exists."""
    data, graph_dir = scenario_paths(root, data_dir, seed)
    stamp = {"scenario": scenario.describe(), "start": scenario.start, "seed": seed}
    marker = data / SCENARIO_FILE
    if (not overwrite and marker.exists() and (graph_dir / "graph_tensors.npz").exists()
            and json.loads(marker.read_text(encoding="utf-8")) == stamp):
        return False
    out = generate_seed(cfg, calib, seed, extra_events=scenario.events)
    write_tables(out.tables, out.manifest, data)
    ds = load_dataset(data)
    graph = build_static_graph(ds, schema)
    tensors = build_graph_tensors(graph, build_panels(ds, graph, schema), schema)
    graph_dir.mkdir(parents=True, exist_ok=True)
    save_graph_tensors(tensors, graph_dir)
    marker.write_text(json.dumps(stamp), encoding="utf-8")
    return True


def seed_calendar(cfg, seed: int) -> tuple[Event, ...]:
    tl = Timeline(weeks=cfg.run.weeks, burn_in=cfg.run.burn_in_weeks, start_date=cfg.run.start_date)
    return calendar_for_seed(cfg, seed, rng_streams(seed)["events"], tl)


def _diff(a, b) -> float:
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    if a.shape != b.shape:
        return float("inf")
    return float((a - b).abs().max()) if a.numel() else 0.0


def start_differences(base, scen, start: int, history_from: int = 1) -> dict[str, float]:
    """Max abs difference of everything the model reads at `start` (known-only state, past weeks'
    inputs and replayed states). Empty dict = identical."""
    out = {}
    sb, ss = base.state_at(start, known_only=True), scen.state_at(start, known_only=True)
    parts = {"on_hand": (sb.wm.on_hand, ss.wm.on_hand), "pipeline": (sb.wm.pipeline, ss.wm.pipeline),
             "backlog": (sb.wm.backlog.total(), ss.wm.backlog.total()), "trailing": (sb.trailing, ss.trailing),
             "used": (sb.used, ss.used), "book_qty": (sb.book.qty, ss.book.qty),
             "book_arrival": (sb.book.arrival, ss.book.arrival), "book_delivered": (sb.book.delivered, ss.book.delivered)}
    for name, (a, b) in parts.items():
        d = _diff(a, b)
        if d > 1e-9:
            out[f"state.{name}"] = d
    for t, v in base.tensors.x.items():
        lo, hi = base.tensors.week_position(history_from), base.tensors.week_position(start)
        d = _diff(np.asarray(v[lo:hi + 1], dtype=np.float64), np.asarray(scen.tensors.x[t][lo:hi + 1], dtype=np.float64))
        if d > 1e-9:
            out[f"rows.{t}"] = d
    lo, hi = base.tensors.week_position(history_from), base.tensors.week_position(start)
    d = _diff(np.asarray(base.tensors.global_x[lo:hi + 1], dtype=np.float64),
              np.asarray(scen.tensors.global_x[lo:hi + 1], dtype=np.float64))
    if d > 1e-9:
        out["rows.global"] = d
    return out
