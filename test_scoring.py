import pytest
from fonzi2.scoring.ensemble import Component, composite_score


def test_missing_component_weights_are_renormalized():
    result = composite_score([
        Component("technical", 80, 0.5),
        Component("fundamental", None, 0.5, available=False),
    ])
    assert result.score == 80
    assert result.coverage_weight == 0.5


def test_negative_weights_rejected():
    with pytest.raises(ValueError):
        composite_score([Component("bad", 50, -1)])
