"""Strategy signal agents: momentum, mean-reversion, funding, RL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, SignalPacket
from tl_trading.config import AppConfig
from tl_trading.utils.math import project_market_neutral


def _safe_conf(x: np.ndarray) -> float:
    """Confidence proxy from cross-sectional dispersion of scores.

    Empty / all-non-finite → floor confidence (never NaN).
    """
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return 0.05
    s = float(np.std(a))
    if not np.isfinite(s) or s < 0:
        return 0.05
    return float(np.clip(s / (s + 0.5), 0.05, 1.0))


class MomentumAgent(BaseAgent):
    """Long risk-adjusted / residual momentum, short laggards (CS).

    Goal-oriented blend: weights favor factors that won OOS return/sharpe/mdd
    scans under 5+2bps with cost-aware rebalance (ir_mom_24, resid_mom, mom_24).
    """

    role = AgentRole.MOMENTUM

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        feature_name: str = "ir_mom_24",
        target_gross: float | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.feature_name = feature_name
        self.target_gross = target_gross if target_gross is not None else cfg.target_gross
        self.feat_idx = 0
        # (idx, blend_weight)
        self._blend: list[tuple[int, float]] = []
        self.panel: dict | None = None

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        # name -> relative importance from goal scan
        wanted = [
            ("ir_mom_24", 1.00),
            ("resid_mom_24", 0.85),
            ("mom_24", 0.70),
            ("mom_skip", 0.35),
            ("efficiency_24", 0.35),
            ("rel_str_24", 0.30),
            ("mom_24_ex1", 0.25),
            ("mom_accel", 0.20),
            ("trend_intensity", 0.20),
            ("liq_mom_24", 0.15),
            ("mom_72", 0.15),
        ]
        self._blend = []
        for nm, w in wanted:
            if nm in names:
                self._blend.append((names.index(nm), w))
        if not self._blend:
            self._blend = [(0, 1.0)]
        self.feat_idx = self._blend[0][0]
        self.feature_name = names[self.feat_idx] if names else self.feature_name
        logger.info(
            "[MomentumAgent] goal-blend n={} primary={} weights={}",
            len(self._blend),
            self.feature_name,
            [round(w, 2) for _, w in self._blend[:5]],
        )

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        rows = []
        wts = []
        for idx, w in self._blend:
            rows.append(self.panel["features"][t, :, idx].astype(np.float64))
            wts.append(w)
        wts_a = np.asarray(wts, dtype=np.float64)
        wts_a = wts_a / (wts_a.sum() + 1e-12)
        scores = np.average(np.vstack(rows), axis=0, weights=wts_a)
        w = project_market_neutral(scores, target_gross=self.target_gross)
        conf = _safe_conf(scores)
        pkt = SignalPacket(
            agent=self.name,
            scores=scores,
            weights=w,
            confidence=conf,
            meta={"blend": self._blend, "primary": self.feature_name},
        )
        self.publish("signal.momentum", pkt.to_dict())
        return pkt


class MeanReversionAgent(BaseAgent):
    """Fade short-horizon moves, preferably vol-scaled (rev_strength)."""

    role = AgentRole.MEAN_REVERSION

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        feature_name: str = "rev_strength",
        target_gross: float | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.feature_name = feature_name
        self.target_gross = target_gross if target_gross is not None else cfg.target_gross
        self.feat_idx = 0
        self._blend_idx: list[int] = []
        self.panel: dict | None = None

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        candidates = ["rev_strength", "ret_1", "resid_1", "oc_ret"]
        self._blend_idx = []
        for c in candidates:
            if c in names:
                self._blend_idx.append(names.index(c))
        if not self._blend_idx:
            self._blend_idx = [0]
        self.feat_idx = self._blend_idx[0]
        self.feature_name = names[self.feat_idx] if names else self.feature_name
        logger.info("[MeanReversionAgent] blend idx={} primary={}", self._blend_idx, self.feature_name)

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        rows = []
        names = self.panel["feature_names"]
        for i in self._blend_idx:
            col = self.panel["features"][t, :, i].astype(np.float64)
            # ret_1 / resid_1 / oc_ret: invert; rev_strength already contrarian
            if names[i] in ("ret_1", "resid_1", "oc_ret"):
                col = -col
            rows.append(col)
        scores = np.mean(np.vstack(rows), axis=0)
        w = project_market_neutral(scores, target_gross=self.target_gross)
        conf = _safe_conf(scores)
        pkt = SignalPacket(
            agent=self.name,
            scores=scores,
            weights=w,
            confidence=conf,
            meta={"features": self._blend_idx, "mode": "contrarian"},
        )
        self.publish("signal.mean_reversion", pkt.to_dict())
        return pkt


class FundingAgent(BaseAgent):
    """Prefer short high-funding / long low-funding (carry-style)."""

    role = AgentRole.FUNDING

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        target_gross: float | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.target_gross = target_gross if target_gross is not None else cfg.target_gross
        self.panel: dict | None = None
        self.feat_idx: int | None = None

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        names = context.get("feature_names") or self.panel["feature_names"]
        self.feat_idx = names.index("funding") if "funding" in names else None
        logger.info("[FundingAgent] funding feature idx={}", self.feat_idx)

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        n = self.panel["features"].shape[1]
        if self.feat_idx is not None:
            # high funding → short (score negative)
            scores = -self.panel["features"][t, :, self.feat_idx].astype(np.float64)
        else:
            # fall back to raw funding panel channel
            scores = -self.panel["funding"][t].astype(np.float64)
        if not np.any(np.abs(scores) > 1e-12):
            scores = np.zeros(n, dtype=np.float64)
        w = project_market_neutral(scores, target_gross=self.target_gross)
        conf = _safe_conf(scores) if np.any(scores) else 0.05
        pkt = SignalPacket(agent=self.name, scores=scores, weights=w, confidence=conf, meta={})
        self.publish("signal.funding", pkt.to_dict())
        return pkt


class RLAgent(BaseAgent):
    """LSTM-PPO policy agent (optional if model checkpoint exists)."""

    role = AgentRole.RL

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        model_path: str | Path | None = None,
        target_gross: float | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.model_path = Path(model_path) if model_path else None
        self.target_gross = target_gross if target_gross is not None else cfg.target_gross
        self.model = None
        self.lstm_states = None
        self.episode_start = np.ones((1,), dtype=bool)
        self.panel: dict | None = None
        self._weights = None
        self._equity = 10_000.0
        self._peak = 10_000.0
        self.enabled = True

    def setup(self, context: dict[str, Any]) -> None:
        self.panel = context["panel"]
        n = self.panel["features"].shape[1]
        self._weights = np.zeros(n, dtype=np.float64)
        self._equity = float(context.get("initial_equity", self.cfg.backtest.initial_equity))
        self._peak = self._equity
        path = self.model_path or self._find_latest_model()
        if path is None or not Path(path).exists():
            logger.warning("[RLAgent] no model found — agent disabled")
            self.enabled = False
            return
        from sb3_contrib import RecurrentPPO

        self.model = RecurrentPPO.load(str(path), device=self.cfg.train.device)
        # Validate observation dimension against current panel (prevent silent mis-load)
        expected = int(n * self.panel["features"].shape[2] + n + 3)
        try:
            got = int(self.model.observation_space.shape[0])  # type: ignore[index]
        except Exception:
            got = -1
        if got > 0 and got != expected:
            logger.error(
                "[RLAgent] obs dim mismatch model={} panel={} — disabling RL "
                "(retrain on current panel)",
                got,
                expected,
            )
            self.model = None
            self.enabled = False
            return
        self.model_path = Path(path)
        self.lstm_states = None
        self.episode_start = np.ones((1,), dtype=bool)
        logger.info("[RLAgent] loaded {} (obs_dim={})", path, expected)

    def _find_latest_model(self) -> Path | None:
        d = Path(self.cfg.model_dir)
        if not d.exists():
            return None
        zips = sorted(d.glob("ppo_lstm_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        return zips[0] if zips else None

    def _obs(self, t: int) -> np.ndarray:
        assert self.panel is not None and self._weights is not None
        market = self.panel["features"][t].reshape(-1).astype(np.float32)
        net = float(np.sum(self._weights))
        gross = float(np.sum(np.abs(self._weights)))
        dd = 0.0 if self._peak <= 0 else (self._peak - self._equity) / self._peak
        port = np.concatenate(
            [self._weights.astype(np.float32), np.array([net, gross, dd], dtype=np.float32)]
        )
        return np.clip(np.concatenate([market, port]), -10.0, 10.0)

    def generate(self, t: int) -> SignalPacket:
        assert self.panel is not None
        n = self.panel["features"].shape[1]
        if not self.enabled or self.model is None:
            z = np.zeros(n, dtype=np.float64)
            return SignalPacket(agent=self.name, scores=z, weights=z, confidence=0.0, meta={"disabled": True})

        obs = self._obs(t)
        action, self.lstm_states = self.model.predict(
            obs,
            state=self.lstm_states,
            episode_start=self.episode_start,
            deterministic=True,
        )
        self.episode_start = np.zeros((1,), dtype=bool)
        scores = np.asarray(action, dtype=np.float64).reshape(n)
        w = project_market_neutral(scores, target_gross=self.target_gross)
        # Realize PREVIOUS bar's return into equity/peak (no same-bar look-ahead into obs).
        # returns[t-1] is the return earned by weights chosen at t-1 over (t-1 → t).
        if self._weights is not None and t >= 1:
            prev_ret = self.panel["returns"][t - 1]
            pnl = float(np.sum(self._weights * prev_ret))
            if getattr(self.cfg.features, "use_funding", False) and getattr(
                self.cfg.env, "use_funding_pnl", False
            ):
                pnl -= float(np.sum(self._weights * self.panel["funding"][t - 1]))
            self._equity *= 1.0 + pnl
            self._peak = max(self._peak, self._equity)
        self._weights = w
        conf = 0.7  # base trust; meta agent may down-weight by live performance
        pkt = SignalPacket(
            agent=self.name,
            scores=scores,
            weights=w,
            confidence=conf,
            meta={"model": str(self.model_path)},
        )
        self.publish("signal.rl", pkt.to_dict())
        return pkt

    def reset_episode(self) -> None:
        self.lstm_states = None
        self.episode_start = np.ones((1,), dtype=bool)
        if self.panel is not None:
            self._weights = np.zeros(self.panel["features"].shape[1], dtype=np.float64)
