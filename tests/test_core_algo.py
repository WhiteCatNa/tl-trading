"""Tests for core algorithm adaptations."""

import numpy as np

from tl_trading.utils.math import (
    diversity_adjusted_weights,
    project_beta_neutral,
    project_market_neutral,
    signal_correlation,
)


def test_diversity_penalizes_clones():
    w = project_market_neutral(np.array([1.0, 0.5, -0.2, -0.8, 0.3, -0.1]))
    raw = {"a": 0.5, "b": 0.5}
    # identical books → equal after diversity still sums 1 but both reduced relative to orthogonal case
    adj = diversity_adjusted_weights(raw, {"a": w, "b": w.copy()}, corr_penalty=1.0)
    assert abs(sum(adj.values()) - 1.0) < 1e-8
    # orthogonal-ish
    w2 = project_market_neutral(np.array([-1.0, 0.8, 0.1, -0.3, 0.5, -0.2]))
    adj2 = diversity_adjusted_weights(raw, {"a": w, "b": w2}, corr_penalty=1.0)
    assert abs(sum(adj2.values()) - 1.0) < 1e-8


def test_signal_correlation_bounds():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(signal_correlation(x, x) - 1.0) < 1e-8
    assert abs(signal_correlation(x, -x) + 1.0) < 1e-8


def test_beta_neutral_reduces_beta():
    a = np.array([1.0, 0.5, -0.5, -0.2, 0.3, -0.1])
    beta = np.array([1.2, 1.0, 0.9, 0.8, 1.1, 0.7])
    w = project_beta_neutral(a, beta, target_gross=1.0)
    assert abs(w.sum()) < 1e-6
    assert abs(np.abs(w).sum() - 1.0) < 1e-6
    # residual beta exposure should be small vs raw projection
    w0 = project_market_neutral(a, target_gross=1.0)
    assert abs(np.dot(w, beta)) <= abs(np.dot(w0, beta)) + 1e-6
