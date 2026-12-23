"""How much of the E1 error comes from not knowing when the orders open at the start will arrive?

    python scripts/e1_open_orders_test.py       # logged decisions replayed, all E1 start weeks, 8 weeks

`promised`: the start state a planner has (open orders arrive as promised; HGWM draws their slips).
`true`: the same run given the true arrivals of the orders open at the start (not available in real
use; a diagnostic only). Everything ordered later is predicted in both. Writes open_orders_test.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e1_closed_loop_check import replay_records  # noqa: E402
from e2_rank_policies import DEFAULT_CONFIG, ModelSet, start_weeks  # noqa: E402

from hgwm.graph.schema import load_schema  # noqa: E402
from hgwm.policy.closed_loop_check import compare, error_table, item_sets, path_summary  # noqa: E402
from hgwm.transition.history import HistoryWorld, customer_patience, history_frame  # noqa: E402

H, HORIZONS, PATHS = 8, (1, 4, 8), 4


def main() -> int:
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
    schema, patience = load_schema(ROOT / "config" / "network.yaml"), customer_patience(ROOT / cfg["generator_config"])
    parts = []
    for name, starts in start_weeks(cfg, cfg["datasets"]).items():
        t = time.perf_counter()
        world = HistoryWorld.load(ROOT, name, schema, patience, cfg["data_root"])
        const_y = world.constant_yield(cfg["train_last_week"])
        models = {m: ModelSet(m, cfg["models"][m], world, schema, const_y, cfg["copies"]) for m in ("fixed_rule", "hgwm")}
        prepare = {m: ms.prepare for m, ms in models.items()}
        for t0 in starts:
            weeks = range(t0 + 1, t0 + H + 1)
            exo = {w: world.exogenous(w) for w in weeks}
            truth = history_frame(world, weeks).assign(h=lambda d, t0=t0: d["week"] - t0)
            for known in ("promised", "true"):
                start = world.state_at(t0, known_only=known == "promised")
                for m, ms in models.items():
                    ms.prepare = prepare[m] if known == "promised" else None       # true arrivals: nothing to draw
                    rec = replay_records(start, ms, ms.paths(PATHS), world, exo, H, name)
                    parts.append(compare(path_summary(rec), truth, item_sets(world.net)).assign(run=known, model=m))
        print(f"  {name}: {time.perf_counter() - t:.0f}s", flush=True)
    err = error_table(pd.concat(parts, ignore_index=True), HORIZONS)
    out = ROOT / "artifacts" / "e1_draws_test"
    out.mkdir(parents=True, exist_ok=True)
    err.to_csv(out / "open_orders_test.csv", index=False)
    print(err.pivot_table(index=["quantity", "h"], columns=["model", "run"], values="error_pct").round(1).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
