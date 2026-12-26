"""Source-aware financial value normalization. Never infer units from magnitude."""
from __future__ import annotations
from enum import Enum
import math


class Unit(str, Enum):
    FRACTION = "fraction"
    PERCENT = "percent"
    RATIO = "ratio"
    PERCENT_POINTS = "percent_points"


def finite_number(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def to_percent(value: object, unit: Unit) -> float | None:
    number = finite_number(value)
    if number is None:
        return None
    if unit == Unit.FRACTION:
        return number * 100.0
    if unit in (Unit.PERCENT, Unit.PERCENT_POINTS):
        return number
    raise ValueError(f"Cannot convert {unit} to percent")


def to_ratio(value: object, unit: Unit) -> float | None:
    number = finite_number(value)
    if number is None:
        return None
    if unit == Unit.RATIO:
        return number
    if unit == Unit.PERCENT:
        return number / 100.0
    raise ValueError(f"Cannot convert {unit} to ratio")
