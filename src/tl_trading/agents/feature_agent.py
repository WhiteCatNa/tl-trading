"""FeatureAgent — builds / validates cross-sectional feature panel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus
from tl_trading.config import AppConfig
from tl_trading.data.storage import load_panel
from tl_trading.features.pipeline import build_and_save


class FeatureAgent(BaseAgent):
    role = AgentRole.FEATURE

    def __init__(self, cfg: AppConfig, bus: MessageBus | None = None) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.panel: dict[str, Any] | None = None
        self.feature_names: list[str] = []

    def setup(self, context: dict[str, Any]) -> None:
        offline = bool(context.get("offline_execution", False))
        force = bool(context.get("rebuild_features", False))
        path = Path(self.cfg.feature_dir) / f"panel_{self.cfg.timeframe}.parquet"
        panel_path = path.with_suffix(".npz")
        if offline and force:
            raise RuntimeError("offline setup refuses rebuild_features; provide a prebuilt feature panel")
        if not panel_path.exists():
            if offline:
                raise FileNotFoundError(
                    f"offline setup requires prebuilt feature panel: {panel_path}"
                )
            logger.info("[FeatureAgent] building feature panel ...")
            build_and_save(self.cfg)
            self.publish("features.built", {"path": str(path)})
        elif force:
            logger.info("[FeatureAgent] rebuilding feature panel ...")
            build_and_save(self.cfg)
            self.publish("features.built", {"path": str(path)})
        self.panel = load_panel(path)
        self.feature_names = list(self.panel["feature_names"])
        context["panel"] = self.panel
        context["feature_names"] = self.feature_names
        self._validate()
        self.publish(
            "features.ready",
            {
                "shape": list(self.panel["features"].shape),
                "feature_names": self.feature_names,
            },
        )

    def _validate(self) -> None:
        assert self.panel is not None
        x = self.panel["features"]
        if not np.isfinite(x).all():
            n_bad = int((~np.isfinite(x)).sum())
            logger.warning("[FeatureAgent] non-finite features: {}", n_bad)
            self.panel["features"] = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # CS zscore should be ~0 mean at each t for each feature
        mu = np.abs(self.panel["features"].mean(axis=1)).mean()
        logger.info("[FeatureAgent] mean |cs-mean| across t,f = {:.4f}", mu)

    def index_of(self, name: str, default: int = 0) -> int:
        if name in self.feature_names:
            return self.feature_names.index(name)
        return default
