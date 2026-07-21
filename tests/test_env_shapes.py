"""Env shape and random rollout smoke tests."""

import numpy as np

from tl_trading.envs.portfolio_env import PortfolioEnv


def _toy_panel(t=200, n=5, f=4):
    rng = np.random.default_rng(1)
    features = rng.normal(size=(t, n, f)).astype(np.float32)
    returns = rng.normal(scale=0.01, size=(t, n)).astype(np.float32)
    funding = rng.normal(scale=1e-5, size=(t, n)).astype(np.float32)
    return features, returns, funding


def test_env_spaces_and_step():
    features, returns, funding = _toy_panel()
    env = PortfolioEnv(
        features=features,
        returns=returns,
        funding=funding,
        seq_len=8,
        episode_len=50,
        random_start=False,
        start_idx=10,
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,)
    assert env.action_space.shape == (5,)

    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        assert np.isfinite(reward)
        assert abs(info["net"]) < 1e-6
        assert abs(info["gross"] - 1.0) < 1e-5 or info["gross"] == 0.0
        if term or trunc:
            break


def test_cs_zscore_mean():
    from tl_trading.features.cross_section import cs_zscore

    x = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 12.0]])
    z = cs_zscore(x)
    assert abs(z[0].mean()) < 1e-8
