"""Every panel column has exactly one role; week-k inputs are only start-known columns."""
from __future__ import annotations

import pytest

from hgwm.data import feature_roles as fr


def _all_columns(tensors):
    cols = {t: names for t, names in tensors.feature_names.items()}
    cols[fr.GLOBAL] = tensors.global_feature_names
    return cols


def test_every_seed_column_has_one_known_role(seed_tensors):
    for node_type, names in _all_columns(seed_tensors).items():
        roles = fr.roles_for(node_type, names)
        assert set(roles) == set(names)
        assert set(roles.values()) <= set(fr.ROLES), node_type


def test_every_pilot_panel_column_has_a_role(panels):
    for node_type, panel in panels.by_type.items():
        fr.roles_for(node_type, [c for c in panel.columns if c not in ("week", "node_id")])
    fr.roles_for(fr.GLOBAL, [c for c in panels.global_.columns if c != "week"])


def test_unknown_column_or_type_raises():
    with pytest.raises(fr.FeatureRoleError, match="no feature role"):
        fr.role("ns", "secret_future_receipts")
    with pytest.raises(fr.FeatureRoleError, match="unknown node type"):
        fr.role("warehouse", "on_hand")
    with pytest.raises(fr.FeatureRoleError, match="unknown role"):
        fr.columns_with_role("ns", ["on_hand"], "label")


@pytest.mark.parametrize("node_type,column,expected", [
    ("ns", "on_hand", fr.CLOSE), ("ns", "pipe_k3", fr.CLOSE), ("ns", "yield", fr.CLOSE),
    ("ns", "forecast", fr.START), ("ns", "unit_cost", fr.START),
    ("ns", "exploded_requirement", fr.START),        # from the forecast: known in advance
    ("ns", "demand_exposure_value", fr.START),
    ("ns", "cover_weeks", fr.CLOSE),                  # uses closing stock
    ("ns", "dist_to_binding", fr.CLOSE),              # uses the week's realised utilization
    ("res", "available_capacity", fr.START), ("res", "used", fr.CLOSE),
    ("sup", "otif", fr.NEVER), ("sup", "availability", fr.NEVER),   # generator dials (6E)
    ("sup", "quoted_lt_wk", fr.START), ("sup", "lt_realised_trailing", fr.CLOSE),
    ("global", "price_steel", fr.START),
])
def test_timing(node_type, column, expected):
    assert fr.timing(node_type, column) == expected


def test_start_known_columns_exclude_state_and_outcomes(seed_tensors):
    for node_type, names in _all_columns(seed_tensors).items():
        for c in fr.start_known_columns(node_type, names):
            assert fr.role(node_type, c) not in (fr.STATE, fr.OUTCOME), (node_type, c)
    assert fr.columns_with_role("res", ["used", "nominal_capacity"], fr.OUTCOME) == ("used",)
