"""Position / notional budget controls for dollar-neutral target books."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class PositionBudget:
    max_gross: float = 1.0
    max_weight: float = 0.22
    max_net: float = 0.05
    # USDT notional caps (0 = disabled, use weight-only)
    max_gross_notional: float = 0.0
    max_side_notional: float = 0.0
    max_name_notional: float = 0.0
    # Leverage is a margin constraint. Target weights remain notional / equity.
    leverage: float = 1.0

    def scale_for_equity(self, equity: float) -> "PositionBudget":
        return PositionBudget(
            max_gross=self.max_gross,
            max_weight=self.max_weight,
            max_net=self.max_net,
            max_gross_notional=self.max_gross_notional,
            max_side_notional=self.max_side_notional,
            max_name_notional=self.max_name_notional,
            leverage=self.leverage,
        )


def _positive_finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) and result > 0 else default


def _allocate_capped(scores: np.ndarray, total: float, caps: np.ndarray, eps: float) -> np.ndarray:
    """Allocate one side proportionally with deterministic cap-aware water filling."""
    out = np.zeros_like(scores, dtype=np.float64)
    remaining = min(float(total), float(np.sum(caps)))
    active = (scores > eps) & (caps > eps)
    while remaining > eps and np.any(active):
        basis = scores[active]
        proposal = remaining * basis / float(np.sum(basis))
        room = caps[active] - out[active]
        take = np.minimum(proposal, room)
        out[active] += take
        used = float(np.sum(take))
        if used <= eps:
            break
        remaining -= used
        active = active & (caps - out > eps)
    return out


def _weight_caps(equity: float, budget: PositionBudget) -> tuple[float, float]:
    name_cap = _positive_finite(budget.max_weight, 0.0)
    if budget.max_name_notional > 0:
        name_cap = min(name_cap, float(budget.max_name_notional) / equity)

    side_cap = float("inf")
    if budget.max_side_notional > 0:
        side_cap = min(side_cap, float(budget.max_side_notional) / equity)

    gross_cap = _positive_finite(budget.max_gross, 0.0)
    if budget.max_gross_notional > 0:
        gross_cap = min(gross_cap, float(budget.max_gross_notional) / equity)
    side_cap = min(side_cap, gross_cap / 2.0)
    return name_cap, side_cap


def validate_position_budget(
    weights: np.ndarray,
    equity: float,
    budget: PositionBudget,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Return final hard-constraint diagnostics for a target book."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    finite = bool(np.all(np.isfinite(w)))
    w = np.where(np.isfinite(w), w, 0.0)
    eq = _positive_finite(equity)
    notionals = w * eq if eq else np.zeros_like(w)
    long_notional = float(notionals[notionals > 0].sum()) if np.any(notionals > 0) else 0.0
    short_notional = float((-notionals[notionals < 0]).sum()) if np.any(notionals < 0) else 0.0
    gross = float(np.sum(np.abs(w)))
    net = float(np.sum(w))
    name_cap, side_cap = _weight_caps(eq, budget) if eq else (0.0, 0.0)
    gross_cap = min(
        _positive_finite(budget.max_gross, 0.0),
        float(budget.max_gross_notional) / eq if eq and budget.max_gross_notional > 0 else float("inf"),
    )
    reasons: list[str] = []
    if not finite:
        reasons.append("non-finite weights")
    if eq <= 0:
        reasons.append("invalid equity")
    if gross > gross_cap + eps:
        reasons.append("gross cap exceeded")
    if abs(net) > max(float(budget.max_net), eps) + eps:
        reasons.append("net cap exceeded")
    if w.size and np.max(np.abs(w)) > name_cap + eps:
        reasons.append("name cap exceeded")
    if long_notional / eq > side_cap + eps or short_notional / eq > side_cap + eps:
        reasons.append("side cap exceeded")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "finite": finite,
        "gross": gross,
        "net": net,
        "max_abs_weight": float(np.max(np.abs(w))) if w.size else 0.0,
        "long_notional": long_notional,
        "short_notional": short_notional,
        "gross_notional": long_notional + short_notional,
        "net_notional": float(notionals.sum()),
        "name_weight_cap": name_cap,
        "side_weight_cap": side_cap,
        "gross_weight_cap": gross_cap,
    }


def apply_position_budget(
    weights: np.ndarray,
    equity: float,
    budget: PositionBudget,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return a strictly feasible dollar-neutral target book or a flat book.

    Weights always mean signed notional divided by equity. The allocator first
    establishes the feasible same-size long and short side, then allocates each
    side proportionally subject to each name cap. It never trades exact
    neutrality for a final single-name clip.
    """
    raw = np.asarray(weights, dtype=np.float64).reshape(-1)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    eq = _positive_finite(equity)
    if raw.size < 2 or eq <= 0:
        return np.zeros_like(raw, dtype=np.float64)

    name_cap, side_cap = _weight_caps(eq, budget)
    if name_cap <= eps or side_cap <= eps:
        return np.zeros_like(raw, dtype=np.float64)

    positive = np.maximum(raw, 0.0)
    negative = np.maximum(-raw, 0.0)
    if not np.any(positive > eps) or not np.any(negative > eps):
        return np.zeros_like(raw, dtype=np.float64)

    caps = np.full(raw.size, name_cap, dtype=np.float64)
    long_capacity = min(side_cap, float(np.sum(caps[positive > eps])))
    short_capacity = min(side_cap, float(np.sum(caps[negative > eps])))
    side_total = min(long_capacity, short_capacity)
    if side_total <= eps:
        return np.zeros_like(raw, dtype=np.float64)

    long = _allocate_capped(positive, side_total, caps, eps)
    short = _allocate_capped(negative, side_total, caps, eps)
    # Numerical water-filling may leave unequal dust. Use their common size.
    common = min(float(long.sum()), float(short.sum()))
    if common <= eps:
        return np.zeros_like(raw, dtype=np.float64)
    if long.sum() > common + eps:
        long *= common / float(long.sum())
    if short.sum() > common + eps:
        short *= common / float(short.sum())
    out = long - short

    check = validate_position_budget(out, eq, budget)
    if not check["ok"]:
        return np.zeros_like(raw, dtype=np.float64)
    return out


def weights_to_side_notionals(weights: np.ndarray, equity: float, leverage: float = 1.0) -> dict[str, float]:
    """Describe target notionals; leverage is intentionally not applied here."""
    del leverage
    n = np.asarray(weights, dtype=np.float64) * float(equity)
    return {
        "long_notional": float(n[n > 0].sum()) if np.any(n > 0) else 0.0,
        "short_notional": float((-n[n < 0]).sum()) if np.any(n < 0) else 0.0,
        "gross_notional": float(np.sum(np.abs(n))),
        "net_notional": float(n.sum()),
    }
