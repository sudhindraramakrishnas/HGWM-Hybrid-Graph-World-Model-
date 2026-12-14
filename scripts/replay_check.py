"""Phase 4 acceptance on any data folder: replay every seed through the fixed bookkeeping.

    python scripts/replay_check.py --data-root data_large --config config/data_gen_large.yaml

The realised quantities of every week are fed in; the replayed stock and backlog must equal
tx_ledger / tx_backlog to the unit, every week, for every item. Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hgwm.data.loader import load_dataset
from hgwm.graph.build_graph import build_static_graph
from hgwm.graph.schema import load_schema
from hgwm.transition.history import customer_patience
from hgwm.transition.network import build_wm_network
from hgwm.transition.replay import HistoryReplay, compare_with_history, run_replay


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--config", default=str(ROOT / "config" / "data_gen.yaml"))
    ap.add_argument("--schema", default=str(ROOT / "config" / "network.yaml"))
    args = ap.parse_args(argv)
    base = ROOT / args.data_root
    schema = load_schema(args.schema)
    patience = customer_patience(args.config)
    bad = 0
    for path in sorted(base.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
        ds = load_dataset(path)
        net = build_wm_network(build_static_graph(ds, schema))
        replay = HistoryReplay(ds, net, patience)
        diffs = compare_with_history(replay, run_replay(replay))
        bad += len(diffs)
        print(f"  {path.name}: {len(ds.weeks)} weeks x {net.n} items -> {len(diffs)} mismatches")
        if len(diffs):
            print(diffs.head(10).to_string())
    print("EXACT" if bad == 0 else f"FAILED: {bad} mismatches")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
