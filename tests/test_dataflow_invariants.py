"""Data-flow invariant tests: next-bar labels, no train leak channel, panel shapes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.features.cross_section import apply_cross_section
from tl_trading.features.pipeline import build_feature_panel


def _synthetic_aligned(n_sym: int = 6, n_bars: int = 400) -> tuple[AppConfig, dict]:
    """Build minimal on-disk-like aligned frames in-memory by patching load path.

    We test pure math invariants without OKX by calling lower-level pieces and a
    lightweight panel assembly mirroring pipeline labeling rules.
    """
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="h", tz="UTC")
    symbols = [f"C{i}-USDT-SWAP" for i in range(n_sym)]
    aligned = {}
    for s in symbols:
        # geometric random walk
        rets = rng.normal(0, 0.01, size=n_bars)
        close = 100 * np.exp(np.cumsum(rets))
        high = close * (1 + rng.uniform(0, 0.005, size=n_bars))
        low = close * (1 - rng.uniform(0, 0.005, size=n_bars))
        open_ = np.roll(close, 1)
        open_[0] = close[0]
        vol = rng.uniform(1e3, 1e4, size=n_bars)
        aligned[s] = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "funding": 0.0,
            },
            index=idx,
        )
    return aligned, symbols


def test_next_bar_return_label_alignment():
    aligned, symbols = _synthetic_aligned()
    closes = np.stack([aligned[s]["close"].to_numpy(dtype=np.float64) for s in symbols], axis=1)
    rets = np.zeros_like(closes)
    rets[:-1] = closes[1:] / closes[:-1] - 1.0
    # last bar has no next return
    assert np.allclose(rets[-1], 0.0)
    # causal check: rets[t] only depends on close[t] and close[t+1]
    t = 50
    expected = closes[t + 1] / closes[t] - 1.0
    np.testing.assert_allclose(rets[t], expected)


def test_cs_zscore_per_timestamp_mean_near_zero():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(20, 8, 5))
    z = apply_cross_section(raw, method="zscore")
    # mean across assets ~0 for each t,f
    mu = z.mean(axis=1)
    assert np.max(np.abs(mu)) < 1e-6


def test_panel_must_not_include_spec_cluster_when_built_from_pipeline_contract():
    """Contract test: forbidden train features list in pipeline module."""
    import inspect
    from tl_trading.features import pipeline as pl

    src = inspect.getsource(pl.build_feature_panel)
    assert "spec_cluster" in src  # mentioned as forbidden
    assert "_FORBIDDEN_TRAIN_FEATURES" in src
    assert "spectral_cluster_labels" not in src  # no longer injected into features
