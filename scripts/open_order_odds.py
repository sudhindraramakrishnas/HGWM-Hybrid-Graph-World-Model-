"""Delay-operator odds for every purchase order in the data, per model copy (for open orders).

    python scripts/open_order_odds.py           # the copies named in config/policy_eval.yaml

Each order is scored on the state and conditions of its placement week, exactly as in training
(hgwm.transition.open_order_odds). Writes <model dir>/mlp/<variant>/open_order_odds.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e2_rank_policies import DEFAULT_CONFIG  # noqa: E402
from refit_delay import build_data, head_output  # noqa: E402

from hgwm.operators.model import load_operator_model  # noqa: E402
from hgwm.transition.open_order_odds import ODDS_FILE, PROB_COLUMNS  # noqa: E402


def main() -> int:
    cfg = yaml.safe_load(Path(DEFAULT_CONFIG).read_text(encoding="utf-8"))
    data = build_data()
    for name, d in data.items():
        spec = cfg["models"][name]
        variant_dir = ROOT / spec["dir"] / "mlp" / spec["variant"]
        r = d.rows["lead_time"]
        idx = r.index("train").new_tensor(np.arange(len(r.split)))
        frame = r.frame[["dataset", "sku", "week", "po_id"]]
        parts = []
        for k, member in enumerate(sorted(variant_dir.glob("member_*"))):
            probs, fill = head_output(load_operator_model(member)[0], d, idx)
            parts.append(frame.assign(copy=k, fill=fill, **{c: probs[:, i] for i, c in enumerate(PROB_COLUMNS)}))
        out = pd.concat(parts, ignore_index=True)
        out.to_parquet(variant_dir / ODDS_FILE, index=False)
        late = out[list(PROB_COLUMNS[2:])].sum(1)
        print(f"{name}: {len(frame)} orders x {len(parts)} copies, mean P(late) {late.mean():.3f}, "
              f"mean fill {out['fill'].mean():.3f} -> {variant_dir / ODDS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
