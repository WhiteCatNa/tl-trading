"""CNN extractor + feature viz unit tests."""

import numpy as np
import torch
from gymnasium import spaces

from tl_trading.models.feature_viz import render_feature_process_figure, render_feature_timeline
from tl_trading.models.policies import (
    CNNCrossSectionalExtractor,
    SharedCrossSectionalExtractor,
    build_features_extractor_kwargs,
)


def test_cnn_extractor_shapes():
    n, f = 5, 8
    obs_dim = n * f + n + 3
    space = spaces.Box(low=-10, high=10, shape=(obs_dim,), dtype=np.float32)
    ext = CNNCrossSectionalExtractor(space, n_assets=n, n_features=f, hidden=32, cnn_channels=32)
    x = torch.randn(4, obs_dim)
    y = ext(x)
    assert y.shape == (4, 32 + n + 3)
    assert ext.get_attention() is not None
    assert ext.get_attention().shape[-2:] == (n, 1) or ext.get_attention().shape[-1] == n
    bundle = ext.get_viz_bundle()
    assert "stem" in bundle and "attn" in bundle


def test_build_factory():
    cls, kw = build_features_extractor_kwargs("cnn", n_assets=3, n_features=4)
    assert cls is CNNCrossSectionalExtractor
    cls2, _ = build_features_extractor_kwargs("attn", n_assets=3, n_features=4)
    assert cls2 is SharedCrossSectionalExtractor


def test_feature_viz_smoke(tmp_path):
    t, n, f = 40, 4, 6
    rng = np.random.default_rng(0)
    panel = {
        "features": rng.normal(size=(t, n, f)).astype(np.float32),
        "feature_names": [f"f{i}" for i in range(f)],
        "symbols": [f"C{i}-USDT-SWAP" for i in range(n)],
        "returns": rng.normal(scale=0.01, size=(t, n)).astype(np.float32),
    }
    w = rng.normal(size=n)
    w = w - w.mean()
    raw_a = np.arange(n, dtype=float)
    attn = np.exp(raw_a - raw_a.max())
    attn = attn / attn.sum()
    p1 = render_feature_process_figure(
        panel=panel,
        t=20,
        weights=w,
        attn=attn,
        equity=np.cumsum(rng.normal(size=30)) + 10000,
        step_returns=rng.normal(scale=0.001, size=29),
        turnovers=np.abs(rng.normal(scale=0.05, size=29)),
        out_path=tmp_path / "fp.png",
    )
    assert p1.exists() and p1.stat().st_size > 1000
    p2 = render_feature_timeline(
        panel=panel,
        start=5,
        end=35,
        factor_name="f0",
        weights=rng.normal(size=(30, n)),
        out_path=tmp_path / "tl.png",
    )
    assert p2.exists()
