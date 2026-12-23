"""Late in-house lots and linked supplier delays (hgwm.operators.lateness)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from hgwm.operators.lateness import (HISTORY_WEEKS, Lateness, LotLateness, SeenOrders, SupplierPatches, shift_late,
                                     start_factors)
from hgwm.transition.lateness_start import line_memory

D = torch.float64
LOTS = LotLateness(0.88, 0.8, ((-3.0, 3.5, 2.0), (-2.5, 3.0, 2.0)))


def _gen(s=0):
    return torch.Generator().manual_seed(s)


def test_busy_lines_make_late_lots_more_likely():
    p = LOTS.probability(LOTS.busy(torch.tensor([0.5, 0.95])), torch.tensor([0.0, 0.5], dtype=D), 0)
    assert p[0] < 0.1 < 0.5 < p[1]


def test_memory_uses_past_weeks_only():
    busy = np.array([[1.0], [0.0], [1.0]])
    m = line_memory(LOTS, busy)
    assert np.allclose(m[:, 0], [0, 0.2, 0.16, 0.328])
    changed = line_memory(LOTS, np.array([[1.0], [0.0], [0.0]]))
    assert np.allclose(m[:3], changed[:3])
    assert float(LOTS.advance(torch.tensor(0.16, dtype=D), torch.tensor(1.0, dtype=D))) == pytest.approx(0.328)


def test_linked_draws_keep_the_odds_and_move_together():
    patches = SupplierPatches(0.4, 0.9)
    z = torch.randn(40000, 1, generator=_gen(1), dtype=D).expand(-1, 2)
    late = (patches.uniform(z, _gen(2)) > 0.85).to(D)
    assert late.mean() == pytest.approx(0.15, abs=0.01)                       # same share late
    assert np.corrcoef(late.T.numpy())[0, 1] > 0.15                           # but together
    free = (SupplierPatches(0.0, 0.0).uniform(z, _gen(2)) > 0.85).to(D)
    assert abs(np.corrcoef(free.T.numpy())[0, 1]) < 0.03


def test_draws_above_a_floor():
    patches, z = SupplierPatches(0.4, 0.9), torch.randn(20000, generator=_gen(3), dtype=D)
    u = patches.uniform(z, _gen(4), torch.full_like(z, 0.6))
    assert u.min() >= 0.6 and u.max() <= 1.0


def test_late_deliveries_seen_point_to_a_bad_patch():
    patches = SupplierPatches(0.5, 0.9)
    seen = SeenOrders(np.array([0, 0, 1, 1]), np.array([1, 2, 1, 2]), np.array([0.85, 0.85, 0.0, 0.0]),
                      np.array([1.0, 1.0, 0.85, 0.85]))
    z = start_factors(patches, seen, 3, 4000, _gen(5))
    assert z.shape == (4000, 3, HISTORY_WEEKS)
    now = z[..., 0].mean(0)
    assert now[0] > 0.5 > now[2] + 0.1 and now[1] < now[2] + 0.05 and abs(now[2]) < 0.2


def test_shift_late_moves_only_the_late_share():
    p = torch.tensor([[0.0, 0.8, 0.15, 0.04, 0.01]], dtype=D)
    q = shift_late(p, 0.5, 2)
    assert q.sum() == pytest.approx(1.0) and q[0, 2:].sum() > 0.2
    assert float(q[0, 2] / q[0, 3]) == pytest.approx(0.15 / 0.04)
    assert torch.equal(shift_late(p, 0.0, 2), p)


def test_save_and_load(tmp_path):
    a = Lateness(LOTS, SupplierPatches(0.3, 0.8), 0.1, {"x": 1})
    a.save(tmp_path / "l.json")
    assert Lateness.load(tmp_path / "l.json") == a


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / "data_large" / "seed_0").is_dir(), reason="needs data_large/seed_0")
def test_the_start_reads_nothing_after_the_start_week():
    """Garble every delivery, expedite and line load after the start: the prepared start is the same."""
    from hgwm.graph.schema import load_schema
    from hgwm.transition.history import HistoryWorld, customer_patience
    from hgwm.transition.lateness_start import LatenessStart
    from hgwm.transition.open_order_odds import OpenOrderOdds, load_odds
    from hgwm.transition.rollout_state import expand_state

    folder = ROOT / "artifacts" / "outlook_6g_pretrain_late_only" / "mlp" / "snapshot_full"
    if not (folder / "open_order_odds.parquet").exists():
        pytest.skip("needs the open-order odds")
    world = HistoryWorld.load(ROOT, "seed_0", load_schema(ROOT / "config" / "network.yaml"),
                              customer_patience(ROOT / "config" / "data_gen_large.yaml"), "data_large")
    odds = OpenOrderOdds.from_table(load_odds(folder), list(world.net.skus), "seed_0", 0)
    begin = LatenessStart(world, Lateness(LOTS, SupplierPatches(0.4, 0.9)))
    start = expand_state(world.state_at(150, known_only=True), 8)
    a = begin.prepare(start, odds, _gen(7), None, 0)

    o = begin.orders
    future = ~(o.received <= 150)
    received = o.received.copy()
    received[future] = 151 + np.random.default_rng(0).integers(0, 50, int(future.sum()))
    expedites = {r: [w for w in ws if w <= 150] + [160] for r, ws in o.expedites.items()}
    begin.orders = replace(o, received=received, expedites=expedites)
    begin.load = np.where((begin.weeks > 150)[:, None], 1.0, begin.load)
    b = begin.prepare(start, odds, _gen(7), None, 0)
    assert torch.equal(a.book.arrival, b.book.arrival) and torch.equal(a.supplier_patch, b.supplier_patch)
    assert torch.equal(a.line_memory, b.line_memory)
    open_po = a.book.open_at(150)
    assert bool((a.book.arrival[open_po] >= 151).all()) and not torch.equal(a.book.arrival, start.book.arrival)
