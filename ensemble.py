"""Explainable composite scoring with missing-component weight normalization."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    name: str
    score: float | None
    weight: float
    available: bool = True


@dataclass(frozen=True)
class ScoreResult:
    score: float | None
    coverage_weight: float
    components: tuple[Component, ...]


def composite_score(components: list[Component]) -> ScoreResult:
    if not components:
        return ScoreResult(None, 0.0, ())
    if any(c.weight < 0 for c in components):
        raise ValueError("Weights must be non-negative")
    total_weight = sum(c.weight for c in components)
    if total_weight <= 0:
        raise ValueError("At least one positive weight is required")
    valid = [c for c in components if c.available and c.score is not None]
    valid_weight = sum(c.weight for c in valid)
    if not valid or valid_weight <= 0:
        return ScoreResult(None, 0.0, tuple(components))
    if any(not 0 <= c.score <= 100 for c in valid):
        raise ValueError("Component scores must be within [0, 100]")
    score = sum(c.score * c.weight for c in valid) / valid_weight
    return ScoreResult(round(score, 2), valid_weight / total_weight, tuple(components))
