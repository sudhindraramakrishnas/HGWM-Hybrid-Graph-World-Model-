"""Supplier-delay retraining: early is not an error, only this operator changes."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hgwm.operators.delay_refit import EARLY, late_only_class, merge_early, refit_delay
from hgwm.operators.features import LEADTIME_FEATURES
from hgwm.operators.heads import delay_class
from hgwm.operators.model import build_operator_model
from hgwm.operators.train import RowSet, TrainConfig


def test_early_counts_as_on_time():
    got = late_only_class(delay_class(np.array([-2, -1, 0, 1, 2, 3])))
    assert got.tolist() == [1, 1, 1, 2, 3, 4]
    p = np.array([[0.1, 0.6, 0.2, 0.1, 0.0]])
    assert merge_early(p)[0].tolist() == pytest.approx([0.0, 0.7, 0.2, 0.1, 0.0])
    assert p[0, 0] == 0.1                       # input unchanged


def _data(n=1200):
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(n, len(LEADTIME_FEATURES))), dtype=torch.float32)
    u = rng.random(n)
    late = u < 1 / (1 + np.exp(1.5 - 2 * x[:, 0].numpy()))
    delay = np.where(late, 1, np.where(rng.random(n) < 0.2, -1, 0))
    rows = RowSet(graph_row=torch.arange(n) // 4, sku_pos=torch.zeros(n, dtype=torch.long), features=x,
                  target=torch.ones(n), weight=torch.ones(n),
                  split=np.where(np.arange(n) < 900, "train", "validation"), frame=None, delay_class=delay_class(delay))
    from hgwm.graph.schema import NS
    return SimpleNamespace(rows={"lead_time": rows}, bank=SimpleNamespace(x={NS: torch.zeros(n // 4, 1, 1)})), late


def test_refit_changes_only_the_delay_operator_and_is_calibrated():
    data, late = _data()
    model = build_operator_model({}, [], 0, None, 32, 0.1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    res = refit_delay(model, data, TrainConfig(max_epochs=60, patience=15), seed=0)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())          # source untouched
    after = res.model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items() if "lead_time" not in k)
    assert any(not torch.equal(v, after[k]) for k, v in before.items() if "lead_time" in k)
    with torch.no_grad():
        p = res.model.heads.lead_time(torch.zeros(1200, 32), data.rows["lead_time"].features)[0].numpy()
    assert p[:, EARLY].max() < 1e-6
    assert p[:, 2:].sum(1).mean() == pytest.approx(late.mean(), abs=0.05)
    assert res.best_epoch == 1 + int(np.argmin([h["val_delay"] for h in res.history])) or \
        res.history[res.best_epoch - 1]["val_delay"] <= min(h["val_delay"] for h in res.history) + 1e-3
