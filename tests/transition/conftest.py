"""Transition fixtures: the 7-SKU network as bookkeeping tensors."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def net(graph):
    from hgwm.transition.network import build_wm_network

    return build_wm_network(graph)
