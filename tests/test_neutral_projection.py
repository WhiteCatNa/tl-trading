"""Unit tests for market-neutral projection."""

import numpy as np

from tl_trading.utils.math import project_market_neutral


def test_sum_near_zero():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=10)
        w = project_market_neutral(a, target_gross=1.0)
        assert abs(w.sum()) < 1e-8


def test_gross_exposure():
    a = np.array([1.0, 0.5, -0.2, 0.0, 0.3, -0.8, 0.1, -0.4, 0.2, -0.1])
    w = project_market_neutral(a, target_gross=1.5)
    assert abs(np.abs(w).sum() - 1.5) < 1e-8


def test_zero_action():
    w = project_market_neutral(np.zeros(5), target_gross=1.0)
    assert np.allclose(w, 0.0)
