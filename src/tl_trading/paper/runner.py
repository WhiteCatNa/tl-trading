"""Legacy single-model paper loop (offline last panel bar).

Prefer ``scripts/paper_trade.py`` / ``MultiAgentSystem.run_live_once`` for the
unified multi-agent path. This module remains for simple RL-only dry-runs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.config import AppConfig
from tl_trading.data.storage import load_panel
from tl_trading.paper.broker import PaperBroker
from tl_trading.paper.risk import RiskManager, RiskState
from tl_trading.utils.math import project_market_neutral


def _build_obs(features_t: np.ndarray, weights: np.ndarray, equity: float, peak: float) -> np.ndarray:
    market = features_t.reshape(-1).astype(np.float32)
    net = float(np.sum(weights))
    gross = float(np.sum(np.abs(weights)))
    dd = 0.0 if peak <= 0 else (peak - equity) / peak
    port = np.concatenate([weights.astype(np.float32), np.array([net, gross, dd], dtype=np.float32)])
    return np.clip(np.concatenate([market, port]), -10.0, 10.0)


def run_paper(
    cfg: AppConfig,
    model_path: str | Path | None = None,
    dry_run: bool | None = None,
    max_iterations: int = 1,
    poll_seconds: int | None = None,
) -> list[dict[str, Any]]:
    """Run paper loop. Default max_iterations=1 for safe smoke; set higher for live loop."""
    dry = cfg.paper.dry_run if dry_run is None else dry_run
    poll = poll_seconds if poll_seconds is not None else cfg.paper.poll_seconds

    panel_path = Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet"
    if not panel_path.with_suffix(".npz").exists() and not panel_path.exists():
        raise FileNotFoundError(f"Feature panel not found: {panel_path}. Run build_features first.")

    panel = load_panel(panel_path)
    features = panel["features"]
    n = features.shape[1]
    broker = PaperBroker(cfg.symbols, dry_run=dry)
    risk = RiskManager(
        max_gross=cfg.paper.max_gross,
        max_weight=cfg.paper.max_weight,
        max_daily_loss_pct=cfg.paper.max_daily_loss_pct,
    )

    model = None
    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)
    if model_path:
        from sb3_contrib import RecurrentPPO

        model = RecurrentPPO.load(str(model_path), device=cfg.train.device)
        logger.info("Loaded model {}", model_path)

    equity = broker.fetch_equity()
    peak = equity
    state = RiskState(day_start_equity=equity, equity=equity)
    weights = np.zeros(n, dtype=np.float64)
    logs: list[dict[str, Any]] = []

    for it in range(max_iterations):
        # use latest feature row (offline panel) — live path would refresh data first
        t = features.shape[0] - 1
        obs = _build_obs(features[t], weights, equity, peak)

        if model is not None:
            action, lstm_states = model.predict(
                obs,
                state=lstm_states,
                episode_start=episode_start,
                deterministic=True,
            )
            episode_start = np.zeros((1,), dtype=bool)
            raw = np.asarray(action, dtype=np.float64).reshape(n)
        else:
            # fallback: cross-sectional score from first feature
            raw = features[t, :, 0].astype(np.float64)

        target = project_market_neutral(raw, target_gross=min(cfg.target_gross, cfg.paper.max_gross))
        # Enforce per-name cap: clip + re-neutralize without re-inflating past cap
        max_w = cfg.paper.max_weight
        for _ in range(10):
            over = np.abs(target) > max_w + 1e-12
            if not np.any(over):
                break
            target = np.clip(target, -max_w, max_w)
            target = target - np.mean(target)
            l1 = float(np.sum(np.abs(target)))
            cap = min(cfg.target_gross, cfg.paper.max_gross)
            if l1 > cap + 1e-12:
                target = target / l1 * cap
            # if still over after scale-down of gross only — hard clip and stop
            if np.any(np.abs(target) > max_w + 1e-12):
                target = np.clip(target, -max_w, max_w)
                target = target - np.mean(target)
        target = np.clip(target, -max_w, max_w)

        ok, reasons = risk.allow_trade(state, target)
        entry: dict[str, Any] = {
            "iteration": it,
            "equity": equity,
            "weights": target.tolist(),
            "net": float(np.sum(target)),
            "gross": float(np.sum(np.abs(target))),
            "allowed": ok,
            "reasons": reasons,
            "dry_run": dry,
        }
        if not ok:
            logger.warning("Trade blocked: {}", reasons)
            if any("daily loss" in r or "kill" in r for r in reasons):
                state.killed = True
            logs.append(entry)
            break

        try:
            orders = broker.rebalance_to_weights(target, equity=equity, order_type=cfg.paper.order_type)
            entry["orders"] = [
                {k: v for k, v in o.items() if k != "response"} for o in orders
            ]
            weights = target
            state = risk.on_success(state)
            logger.info(
                "Paper iter {} net={:.4f} gross={:.4f} sum_w={:.2e}",
                it,
                entry["net"],
                entry["gross"],
                float(np.sum(target)),
            )
        except Exception as e:
            state = risk.on_error(state, str(e))
            entry["error"] = str(e)
            logger.error("Paper iteration failed: {}", e)

        logs.append(entry)
        if it < max_iterations - 1:
            time.sleep(poll)

    return logs
