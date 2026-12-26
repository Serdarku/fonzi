import pytest
from fonzi2.fundamental.normalization import Unit, to_percent, to_ratio


def test_fraction_to_percent():
    assert to_percent(0.175, Unit.FRACTION) == pytest.approx(17.5)


def test_percent_is_not_guessed_from_magnitude():
    assert to_percent(1.5, Unit.PERCENT) == pytest.approx(1.5)


def test_ratio_12x_is_not_divided_by_100():
    assert to_ratio(12.0, Unit.RATIO) == pytest.approx(12.0)


def test_percent_debt_equity_to_ratio():
    assert to_ratio(125.0, Unit.PERCENT) == pytest.approx(1.25)
