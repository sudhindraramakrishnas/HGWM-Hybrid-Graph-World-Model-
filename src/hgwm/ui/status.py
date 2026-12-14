"""Traffic-light status per node and week for the network viewer.

Rule-based, from the recorded data only (no model). One config object holds the
thresholds so the viewer and its legend agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OK, LOW, SHORT, EXCESS = "ok", "low", "short", "excess"      # stock
BUSY, STOPPED = "busy", "stopped"                           # line (plus ok / short-of-capacity)
LATE, WATCH = "late", "watch"                               # supplier (plus ok)


@dataclass(frozen=True)
class StatusRules:
    line_red_utilization: float = 0.98
    line_amber_utilization: float = 0.90


RULES = StatusRules()


def stock_status(on_hand: pd.Series, safety_stock: pd.Series, excess_qty: pd.Series,
                 new_backlog: pd.Series | None = None) -> list[str]:
    """short: stock-out or demand not shipped this week; low: below safety stock;
    excess: above the Phase 2 excess threshold; else ok."""
    short = on_hand <= 0
    if new_backlog is not None:
        short = short | (new_backlog > 0)
    out = np.where(short, SHORT, np.where(on_hand < safety_stock, LOW,
                                          np.where(excess_qty > 0, EXCESS, OK)))
    return out.tolist()


def line_status(used: pd.Series, available: pd.Series, installed: pd.Series,
                after_stoppage: pd.Series | None = None, rules: StatusRules = RULES) -> list[str]:
    """`available` includes any overtime; `after_stoppage` is capacity before overtime."""
    after_stoppage = available if after_stoppage is None else after_stoppage
    util = used / available.where(available > 0)
    stopped = available <= 0
    red = stopped | (util >= rules.line_red_utilization)
    amber = (util >= rules.line_amber_utilization) | (after_stoppage < installed)
    out = np.where(stopped, STOPPED, np.where(red, SHORT, np.where(amber, BUSY, OK)))
    return out.tolist()


def supplier_status(late_or_short: pd.Series, overdue_open: pd.Series, requoted: pd.Series) -> list[str]:
    out = np.where(late_or_short > 0, LATE, np.where((overdue_open > 0) | requoted, WATCH, OK))
    return out.tolist()
