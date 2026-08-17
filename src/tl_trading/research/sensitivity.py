"""Deterministic parameter sensitivity helpers for offline research."""

from __future__ import annotations

from itertools import product
from typing import Any, Callable, Iterable


def parameter_grid(**axes: Iterable[Any]) -> list[dict[str, Any]]:
    """Build a deterministic Cartesian grid from named parameter axes."""
    names = list(axes)
    return [dict(zip(names, values)) for values in product(*(list(axes[n]) for n in names))]


def run_sensitivity(
    grid: Iterable[dict[str, Any]],
    evaluate: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate a finite parameter grid; caller supplies the offline evaluator."""
    rows: list[dict[str, Any]] = []
    for params in grid:
        result = dict(evaluate(dict(params)))
        rows.append({**dict(params), **result})
    return rows
