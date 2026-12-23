"""Open orders at the start: delay-operator odds, conditioned on not having arrived."""
import pandas as pd
import pytest
import torch

from hgwm.transition.open_order_odds import OpenOrderOdds, PROB_COLUMNS, still_possible, sample_open_orders_operator
from hgwm.transition.rollout_state import DTYPE, OrderBook, RolloutState
from hgwm.transition.state import WMState


def test_still_possible_drops_delays_already_ruled_out():
    p = torch.tensor([[0.1, 0.6, 0.2, 0.1, 0.0]], dtype=DTYPE)
    # promised 10, start week 10: arriving at week 9 or 10 is ruled out -> only +1 / +2 remain
    got = still_possible(p, torch.tensor([10.0], dtype=DTYPE), 10)
    assert got[0].tolist() == pytest.approx([0, 0, 2 / 3, 1 / 3, 0])
    # not yet due: nothing ruled out
    assert still_possible(p, torch.tensor([15.0], dtype=DTYPE), 10)[0].tolist() == pytest.approx(p[0].tolist())
    # overdue by more than every class: the last class ("3 or more")
    assert still_possible(p, torch.tensor([5.0], dtype=DTYPE), 10)[0].tolist() == [0, 0, 0, 0, 1]


def _odds(skus, rows):
    t = pd.DataFrame([{"dataset": "seed_9", "copy": 0, "sku": s, "week": w, "fill": f,
                       **dict(zip(PROB_COLUMNS, p))} for s, w, p, f in rows])
    return OpenOrderOdds.from_table(t, skus, "seed_9", 0)


def _state(week=10):
    book = OrderBook.empty((), 2, 5, 6)                       # slots = weeks 5..10
    place = lambda b, wk, i, q, prom: b.place(wk, torch.tensor([i == 0, i == 1]), torch.full((2,), q, dtype=DTYPE),  # noqa: E731
                                                 torch.full((2,), q, dtype=DTYPE), torch.full((2,), prom, dtype=DTYPE),
                                                 torch.full((2,), max(prom, week + 1), dtype=DTYPE))
    book = place(book, 7, 0, 100.0, 10.0)                     # item 0: placed week 7, due week 10
    book = place(book, 8, 1, 50.0, 13.0)                      # item 1: placed week 8, due week 13
    wm = WMState(torch.zeros(2, dtype=DTYPE), book.physical(week, 16), None)
    return RolloutState(week=week, wm=wm, book=book, trailing=None, used=None, yield_week=None, observed=None)


def test_sampling_follows_the_conditioned_odds_and_the_fill():
    odds = _odds(["A", "B"], [("A", 7, (0.5, 0.3, 0.2, 0.0, 0.0), 0.9), ("B", 8, (0, 1, 0, 0, 0), 1.0)])
    for seed in range(20):
        out = sample_open_orders_operator(_state(), odds, torch.tensor([True, True]), torch.Generator().manual_seed(seed))
        assert float(out.book.arrival[0, 7 - 5]) == 11       # early / on time ruled out: only +1 left
        assert float(out.book.arrival[1, 8 - 5]) == 13
        assert float(out.book.delivered[0, 7 - 5]) == pytest.approx(90.0)
        assert float(out.wm.pipeline[0, 0]) == pytest.approx(90.0)          # all of item 0 arrives next week


def test_missing_odds_are_an_error():
    odds = _odds(["A", "B"], [("A", 7, (0, 1, 0, 0, 0), 1.0)])
    with pytest.raises(ValueError, match="no odds"):
        sample_open_orders_operator(_state(), odds, torch.tensor([True, True]))


def test_an_order_expedited_before_the_start_is_due_a_week_earlier():
    odds = _odds(["A", "B"], [("A", 7, (0, 1, 0, 0, 0), 1.0), ("B", 8, (0, 1, 0, 0, 0), 1.0)])
    gained = torch.zeros(2, 6, dtype=DTYPE)
    gained[1, 8 - 5] = 1
    out = sample_open_orders_operator(_state(), odds, torch.tensor([True, True]), gained=gained)
    assert float(out.book.arrival[1, 8 - 5]) == 12 and float(out.book.promised[1, 8 - 5]) == 13
