"""Multi-asset market-neutral portfolio Gymnasium environment.

Observation Path A (RecurrentPPO-friendly):
  - Current cross-section features flattened: (N * F,)
  - Portfolio state: current weights (N,) + net + gross + drawdown → (N + 3,)

Reward is **profit-primary** with Sharpe / drawdown / churn penalties
and optional factor-alignment soft bonus (residual momentum etc.).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tl_trading.envs.rewards import RewardTracker, factor_alignment_score
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        returns: np.ndarray,
        funding: np.ndarray | None = None,
        seq_len: int = 32,
        target_gross: float = 1.0,
        fee_bps: float = 5.0,
        slippage_bps: float = 2.0,
        episode_len: int = 720,
        initial_equity: float = 10_000.0,
        turnover_coef: float = 0.05,
        dd_coef: float = 0.35,
        sharpe_coef: float = 0.15,
        vol_pen_coef: float = 0.08,
        factor_align_coef: float = 0.02,
        factor_idx: int | None = None,
        use_funding_pnl: bool = False,
        rebalance_alpha: float = 0.25,
        min_rebalance_l1: float = 0.08,
        random_start: bool = True,
        start_idx: int | None = None,
        end_idx: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        assert features.ndim == 3, "features must be (T, N, F)"
        assert returns.shape[:2] == features.shape[:2]
        self.features = features.astype(np.float32)
        self.returns = returns.astype(np.float32)
        self.funding = (
            funding.astype(np.float32)
            if funding is not None
            else np.zeros_like(self.returns, dtype=np.float32)
        )
        self.T, self.N, self.F = self.features.shape
        self.seq_len = int(seq_len)
        self.target_gross = float(target_gross)
        self.fee = float(fee_bps) / 10_000.0
        self.slippage = float(slippage_bps) / 10_000.0
        self.episode_len = int(episode_len)
        self.initial_equity = float(initial_equity)
        self.use_funding_pnl = bool(use_funding_pnl)
        self.factor_idx = factor_idx
        self.rebalance_alpha = float(rebalance_alpha)
        self.min_rebalance_l1 = float(min_rebalance_l1)
        self.random_start = random_start
        self._fixed_start = start_idx
        self._end_idx = end_idx if end_idx is not None else self.T - 1

        self.reward_tracker = RewardTracker(
            turnover_coef=turnover_coef,
            dd_coef=dd_coef,
            sharpe_coef=sharpe_coef,
            vol_pen_coef=vol_pen_coef,
            factor_align_coef=factor_align_coef,
        )

        self.market_dim = self.N * self.F
        self.port_dim = self.N + 3
        self.obs_dim = self.market_dim + self.port_dim

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.N,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._ep_step = 0
        self._weights = np.zeros(self.N, dtype=np.float64)
        self._equity = self.initial_equity
        self._peak = self.initial_equity
        self._start = 0

    def _portfolio_state(self) -> np.ndarray:
        net = float(np.sum(self._weights))
        gross = float(np.sum(np.abs(self._weights)))
        dd = 0.0 if self._peak <= 0 else (self._peak - self._equity) / self._peak
        return np.concatenate(
            [self._weights.astype(np.float32), np.array([net, gross, dd], dtype=np.float32)]
        )

    def _get_obs(self) -> np.ndarray:
        market = self.features[self._t].reshape(-1)
        port = self._portfolio_state()
        obs = np.concatenate([market, port]).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = options or {}
        min_start = max(self.seq_len, 1)
        max_start = max(min_start, self._end_idx - self.episode_len - 1)

        if "start_idx" in options:
            self._start = int(options["start_idx"])
        elif self._fixed_start is not None:
            self._start = int(self._fixed_start)
        elif self.random_start and max_start > min_start:
            self._start = int(self._rng.integers(min_start, max_start + 1))
        else:
            self._start = min_start

        self._t = self._start
        self._ep_step = 0
        self._weights = np.zeros(self.N, dtype=np.float64)
        self._equity = self.initial_equity
        self._peak = self.initial_equity
        self.reward_tracker.reset()
        return self._get_obs(), {"start": self._start, "equity": self._equity}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64).reshape(self.N)
        raw_w = project_market_neutral(action, target_gross=self.target_gross)
        # Train with same cost-aware book dynamics as live Meta (avoid learning untradeable churn)
        new_w = smooth_weights(
            self._weights, raw_w, alpha=self.rebalance_alpha, target_gross=self.target_gross
        )
        new_w = gate_rebalance(
            self._weights, new_w, min_l1=self.min_rebalance_l1, target_gross=self.target_gross
        )
        turnover = float(np.sum(np.abs(new_w - self._weights)))
        cost_rate = turnover * (self.fee + self.slippage)

        asset_ret = self.returns[self._t]
        fund = self.funding[self._t]
        funding_pnl = -float(np.sum(new_w * fund)) if self.use_funding_pnl else 0.0
        gross_pnl = float(np.sum(new_w * asset_ret))
        pnl = gross_pnl - cost_rate + funding_pnl

        prev_dd = 0.0 if self._peak <= 0 else (self._peak - self._equity) / self._peak
        self._equity = self._equity * (1.0 + pnl)
        self._peak = max(self._peak, self._equity)
        cur_dd = 0.0 if self._peak <= 0 else (self._peak - self._equity) / self._peak
        dd_delta = cur_dd - prev_dd

        # factor alignment soft bonus (e.g. residual momentum channel)
        fa = 0.0
        if self.factor_idx is not None and 0 <= self.factor_idx < self.F:
            fa = factor_alignment_score(new_w, self.features[self._t, :, self.factor_idx])

        reward = self.reward_tracker.step(
            pnl=pnl,
            turnover=turnover,
            drawdown=cur_dd,
            drawdown_delta=dd_delta,
            factor_align=fa,
        )

        self._weights = new_w
        self._t += 1
        self._ep_step += 1

        terminated = self._equity < self.initial_equity * 0.5
        truncated = (self._ep_step >= self.episode_len) or (self._t >= self._end_idx)

        info = {
            "equity": self._equity,
            "weights": self._weights.copy(),
            "turnover": turnover,
            "pnl": pnl,
            "gross": float(np.sum(np.abs(self._weights))),
            "net": float(np.sum(self._weights)),
            "cost_rate": cost_rate,
            "funding_pnl": funding_pnl,
            "drawdown": cur_dd,
            "factor_align": fa,
            "reward": reward,
        }
        obs = (
            self._get_obs()
            if not (terminated or truncated)
            else np.zeros(self.obs_dim, dtype=np.float32)
        )
        return obs, float(reward), bool(terminated), bool(truncated), info
