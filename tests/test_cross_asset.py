"""Tests for cross-asset co-movement utilities."""

import numpy as np
import pandas as pd

from tl_trading.features.cross_asset import compress_weights_by_corr
from tl_trading.utils.math import project_market_neutral


def test_cluster_compress_reduces_correlated_book():
    rng = np.random.default_rng(0)
    f1 = rng.normal(size=80)
    f2 = f1 + rng.normal(scale=0.05, size=80)
    f3 = rng.normal(size=80)
    X = np.column_stack([f1, f1 + 0.01, f2, f3, -f1, rng.normal(size=80)])
    w = project_market_neutral(np.array([1.0, 1.0, 1.0, -0.5, -1.5, -1.0]), target_gross=1.0)
    before = float(np.sum(np.abs(w[:3])))
    out = compress_weights_by_corr(w, X, corr_thresh=0.8, max_cluster_share=0.35)
    assert abs(np.sum(np.abs(out)) - 1.0) < 1e-6
    assert abs(out.sum()) < 1e-6
    # correlated trio exposure should not increase; preferably shrink
    assert float(np.sum(np.abs(out[:3]))) <= before + 1e-6


def test_cluster_compress_noop_on_short_window():
    w = project_market_neutral(np.arange(5, dtype=float), target_gross=1.0)
    X = np.random.randn(5, 5)
    out = compress_weights_by_corr(w, X, corr_thresh=0.9)
    np.testing.assert_allclose(out, w)
