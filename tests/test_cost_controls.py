"""Tests for cost-aware rebalance controls (profitability fix)."""

import numpy as np

from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights


def test_smooth_weights_reduces_turnover():
    rng = np.random.default_rng(0)
    prev = project_market_neutral(rng.normal(size=8), target_gross=1.0)
    target = project_market_neutral(rng.normal(size=8), target_gross=1.0)
    full = project_market_neutral(target, target_gross=1.0)
    sm = smooth_weights(prev, target, alpha=0.2, target_gross=1.0)
    to_full = float(np.sum(np.abs(full - prev)))
    to_sm = float(np.sum(np.abs(sm - prev)))
    assert to_sm < to_full + 1e-9
    assert abs(sm.sum()) < 1e-7
    assert abs(np.sum(np.abs(sm)) - 1.0) < 1e-6


def test_gate_rebalance_holds_small_changes():
    prev = project_market_neutral(np.array([1.0, 0.5, -0.5, -1.0]), target_gross=1.0)
    # tiny target drift
    target = prev + np.array([0.01, -0.01, 0.005, -0.005])
    held = gate_rebalance(prev, target, min_l1=0.2, target_gross=1.0)
    np.testing.assert_allclose(held, prev)
    # large change
    target2 = project_market_neutral(np.array([-1.0, -0.5, 0.5, 1.0]), target_gross=1.0)
    moved = gate_rebalance(prev, target2, min_l1=0.05, target_gross=1.0)
    assert float(np.sum(np.abs(moved - prev))) > 0.05
