"""DataAgent — loads / refreshes multi-asset panel and raw market data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus
from tl_trading.config import AppConfig
from tl_trading.data.collector import collect_universe, load_aligned_universe
from tl_trading.data.okx_client import OkxClient
from tl_trading.data.storage import load_panel


class DataAgent(BaseAgent):
    role = AgentRole.DATA

    def __init__(self, cfg: AppConfig, bus: MessageBus | None = None) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.panel: dict[str, Any] | None = None
        self.aligned: dict | None = None

    def setup(self, context: dict[str, Any]) -> None:
        refresh = bool(context.get("refresh_data", False))
        if refresh:
            self.refresh()
        self.load_panel()
        context["panel"] = self.panel
        self.publish("data.ready", {"t": self.panel["features"].shape[0] if self.panel else 0})

    def refresh(self) -> dict[str, Path]:
        logger.info("[DataAgent] collecting universe from OKX ...")
        client = OkxClient(demo=True)
        paths = collect_universe(self.cfg, client=client)
        self.publish("data.collected", {"n_symbols": len(paths), "paths": {k: str(v) for k, v in paths.items()}})
        return paths

    def load_panel(self, panel_path: str | Path | None = None) -> dict[str, Any]:
        path = Path(panel_path) if panel_path else Path(self.cfg.feature_dir) / f"panel_{self.cfg.timeframe}.parquet"
        if not path.with_suffix(".npz").exists() and path.suffix != ".npz":
            # allow missing — FeatureAgent may rebuild
            logger.warning("[DataAgent] panel not found at {}", path)
            self.panel = None
            return {}
        self.panel = load_panel(path)
        logger.info(
            "[DataAgent] panel loaded T={} N={} F={}",
            self.panel["features"].shape[0],
            self.panel["features"].shape[1],
            self.panel["features"].shape[2],
        )
        return self.panel

    def load_aligned(self) -> dict:
        self.aligned = load_aligned_universe(self.cfg)
        return self.aligned

    def slice(self, start: int = 0, end: int | None = None) -> dict[str, Any]:
        if self.panel is None:
            raise RuntimeError("Panel not loaded")
        end = self.panel["features"].shape[0] if end is None else end
        return {
            "features": self.panel["features"][start:end],
            "returns": self.panel["returns"][start:end],
            "funding": self.panel["funding"][start:end],
            "timestamps": self.panel["timestamps"][start:end],
            "symbols": self.panel["symbols"],
            "feature_names": self.panel["feature_names"],
        }
