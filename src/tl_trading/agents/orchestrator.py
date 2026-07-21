"""System orchestrator — wires all agents into a complete trading pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import MessageBus
from tl_trading.agents.data_agent import DataAgent
from tl_trading.agents.execution_agent import ExecutionAgent
from tl_trading.agents.feature_agent import FeatureAgent
from tl_trading.agents.meta_agent import MetaAgent
from tl_trading.agents.monitor_agent import MonitorAgent
from tl_trading.agents.quality_agent import QualityFactorAgent
from tl_trading.agents.regime_agent import RegimeAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.agents.signals import FundingAgent, MeanReversionAgent, MomentumAgent, RLAgent
from tl_trading.backtest.engine import run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import AppConfig
from tl_trading.train.walk_forward import single_split


@dataclass
class SystemConfig:
    enable_momentum: bool = True
    enable_mean_reversion: bool = True
    enable_funding: bool = False
    enable_quality: bool = True
    enable_rl: bool = True
    enable_regime: bool = True
    adaptive_meta: bool = True
    agent_prior: dict[str, float] | None = None
    vol_target: float | None = None
    model_path: str | None = None
    rebuild_features: bool = False
    refresh_data: bool = False
    corr_penalty: float = 0.65
    meta_shrink: float = 0.05
    # Cost control — hourly full rebalance destroys CS edge after fees
    rebalance_alpha: float = 0.20
    min_rebalance_l1: float = 0.10


class MultiAgentSystem:
    """
    Full multi-agent stack:

      Data → Feature → [Momentum | MR | Funding | RL] → Meta → Risk → Execution
                                   ↑                        ↓
                                Monitor ←—————— MessageBus ————→
    """

    def __init__(
        self,
        cfg: AppConfig,
        system: SystemConfig | None = None,
        dry_run: bool = True,
        risk_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.system = system or SystemConfig()
        self.risk_cfg = risk_cfg or {}
        self.bus = MessageBus()

        self.monitor = MonitorAgent(self.bus, log_dir=Path(cfg.log_dir) / "agents")
        self.data_agent = DataAgent(cfg, bus=self.bus)
        self.feature_agent = FeatureAgent(cfg, bus=self.bus)

        self.signal_agents: dict[str, Any] = {}
        if self.system.enable_momentum:
            self.signal_agents["momentum"] = MomentumAgent(cfg, bus=self.bus)
        if self.system.enable_mean_reversion:
            self.signal_agents["mean_reversion"] = MeanReversionAgent(cfg, bus=self.bus)
        if self.system.enable_funding:
            self.signal_agents["funding"] = FundingAgent(cfg, bus=self.bus)
        if getattr(self.system, "enable_quality", True):
            self.signal_agents["quality"] = QualityFactorAgent(cfg, bus=self.bus)
        if self.system.enable_rl:
            self.signal_agents["rl"] = RLAgent(cfg, bus=self.bus, model_path=self.system.model_path)

        self.meta = MetaAgent(
            cfg,
            bus=self.bus,
            prior=self.system.agent_prior,
            adaptive=self.system.adaptive_meta,
            corr_penalty=self.system.corr_penalty,
            shrink=self.system.meta_shrink,
            rebalance_alpha=getattr(self.system, "rebalance_alpha", 0.20),
            min_rebalance_l1=getattr(self.system, "min_rebalance_l1", 0.10),
        )
        self.regime = RegimeAgent(bus=self.bus) if self.system.enable_regime else None
        self.risk = RiskAgent(cfg, bus=self.bus)
        self.execution = ExecutionAgent(cfg, bus=self.bus, dry_run=dry_run)

        self._context: dict[str, Any] = {}
        self._ready = False
        self._trace: list[dict[str, Any]] = []

    def setup(self) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "rebuild_features": self.system.rebuild_features,
            "refresh_data": self.system.refresh_data,
            "initial_equity": self.cfg.backtest.initial_equity,
            "agent_prior": self.system.agent_prior or {},
            "vol_target": self.system.vol_target,
            "n_assets": self.cfg.n_assets,
            "corr_penalty": self.system.corr_penalty,
            "meta_shrink": self.system.meta_shrink,
            "rebalance_alpha": getattr(self.system, "rebalance_alpha", 0.20),
            "min_rebalance_l1": getattr(self.system, "min_rebalance_l1", 0.10),
            "risk_cfg": self.risk_cfg,
        }
        self.monitor.setup(ctx)

        # Data + features
        if self.system.refresh_data:
            self.data_agent.setup(ctx)
        self.feature_agent.setup(ctx)
        if ctx.get("panel") is None:
            self.data_agent.setup(ctx)
        panel = ctx["panel"]
        ctx["n_assets"] = panel["features"].shape[1]
        ctx["feature_names"] = panel["feature_names"]
        ctx["symbols"] = panel["symbols"]

        for agent in self.signal_agents.values():
            agent.setup(ctx)
        if self.regime is not None:
            self.regime.setup(ctx)
        self.meta.setup(ctx)
        self.risk.setup(ctx)
        self.execution.setup(ctx)

        health = [
            self.monitor.health(),
            self.data_agent.health(),
            self.feature_agent.health(),
            *[a.health() for a in self.signal_agents.values()],
            self.meta.health(),
            self.risk.health(),
            self.execution.health(),
        ]
        if self.regime is not None:
            health.append(self.regime.health())
        self.monitor.record_health(health)
        self._context = ctx
        self._ready = True
        self._trace = []
        logger.info(
            "[Orchestrator] ready | agents={} | regime={} | panel T={}",
            list(self.signal_agents.keys()),
            self.regime is not None,
            panel["features"].shape[0],
        )
        return ctx

    def step(self, t: int) -> dict[str, Any]:
        """One bar: regime → signals → meta → risk → execute."""
        if not self._ready:
            self.setup()
        panel = self._context["panel"]
        regime_state = "n/a"
        if self.regime is not None:
            regime_state, scales = self.regime.detect(t)
            self.meta.set_regime_scales(scales)

        signals = {}
        for name, agent in self.signal_agents.items():
            if not getattr(agent, "enabled", True):
                continue
            pkt = agent.generate(t)
            signals[name] = pkt

        decision = self.meta.combine(signals, target_gross=self.cfg.target_gross)
        self.risk.set_time(t)
        decision = self.risk.filter(decision)
        fill = self.execution.execute(decision)

        if t < panel["returns"].shape[0]:
            attr = self.meta.attribution(panel["returns"][t])
        else:
            attr = {}

        row = {
            "t": t,
            "regime": regime_state,
            "decision": decision.to_dict(),
            "fill": fill,
            "attribution": attr,
            "agent_weights": decision.agent_weights,
        }
        self._trace.append(
            {
                "t": t,
                "regime": regime_state,
                "agent_weights": decision.agent_weights,
                "weights": decision.weights.tolist(),
                "gross": decision.gross,
                "net": decision.net,
                "allowed": decision.allowed,
                "attribution": attr,
                "risk_scale": decision.risk_scale,
            }
        )
        return row

    def run_live_once(self) -> dict[str, Any]:
        """Use last bar of panel as 'now' (paper/dry-run)."""
        if not self._ready:
            self.setup()
        t = self._context["panel"]["features"].shape[0] - 1
        result = self.step(t)
        self.monitor.write_summary(
            {
                "mode": "live_once",
                "t": t,
                "decision": result["decision"],
                "fill": {k: v for k, v in result["fill"].items() if k != "orders"},
                "agent_weights": result["agent_weights"],
            }
        )
        return result

    def run_backtest(
        self,
        start: int | None = None,
        end: int | None = None,
        split: str = "test",
    ) -> dict[str, Any]:
        """Roll multi-agent policy over a historical window."""
        if not self._ready:
            self.setup()
        panel = self._context["panel"]
        t_all = panel["features"].shape[0]
        sp = single_split(t_all, train_ratio=self.cfg.train.train_ratio, val_ratio=0.1)
        if start is None or end is None:
            if split == "test":
                start, end = sp.val_end, sp.test_end - 1
            elif split == "val":
                start, end = sp.train_end, sp.val_end - 1
            else:
                start, end = max(self.cfg.seq_len, 1), t_all - 1
        start = max(int(start), 1)
        end = min(int(end), t_all - 1)

        # reset stateful agents
        if "rl" in self.signal_agents:
            self.signal_agents["rl"].reset_episode()
        self.risk.setup(self._context)
        self.meta.reset_state()
        self._trace = []
        n = panel["features"].shape[1]
        self.execution.current_weights = np.zeros(n, dtype=np.float64)
        self.execution.equity = self.cfg.backtest.initial_equity

        weight_rows = []
        step_logs = []
        for t in range(start, end):
            out = self.step(t)
            w = np.asarray(out["decision"]["weights"], dtype=np.float64)
            weight_rows.append(w)
            step_pnl = float(np.sum(w * panel["returns"][t]))
            # funding only if enabled in model config
            if getattr(self.cfg.features, "use_funding", False) and getattr(
                self.cfg.env, "use_funding_pnl", False
            ):
                step_pnl -= float(np.sum(w * panel["funding"][t]))
            if weight_rows:
                prev = weight_rows[-2] if len(weight_rows) > 1 else np.zeros_like(w)
                turnover = float(np.sum(np.abs(w - prev)))
                step_pnl -= turnover * (
                    (self.cfg.backtest.fee_bps + self.cfg.backtest.slippage_bps) / 10_000.0
                )
            self.risk.on_step_return(step_pnl)
            self.execution.set_equity(self.risk.state.equity)
            step_logs.append(
                {
                    "t": t,
                    "regime": out.get("regime"),
                    "gross": out["decision"]["gross"],
                    "net": out["decision"]["net"],
                    "allowed": out["decision"]["allowed"],
                    "agent_weights": out["agent_weights"],
                    "attribution": out["attribution"],
                }
            )

        weights = np.vstack(weight_rows) if weight_rows else np.zeros((0, n))
        sim = run_backtest_weights(
            weights=weights,
            returns=panel["returns"][start:end],
            funding=panel["funding"][start:end],
            fee_bps=self.cfg.backtest.fee_bps,
            slippage_bps=self.cfg.backtest.slippage_bps,
            initial_equity=self.cfg.backtest.initial_equity,
            target_gross=self.cfg.target_gross,
            project=False,
        )
        metrics = compute_metrics(
            equity=sim["equity"],
            step_returns=sim["step_returns"],
            turnovers=sim["turnovers"],
            nets=sim["nets"],
            grosses=sim["grosses"],
            timeframe=self.cfg.timeframe,
        )
        metrics.update(
            {
                "start": start,
                "end": end,
                "split": split,
                "agents": list(self.signal_agents.keys()),
                "mode": "multi_agent",
            }
        )

        if step_logs:
            keys = set()
            for s in step_logs:
                keys.update(s["agent_weights"].keys())
            avg_aw = {
                k: float(np.mean([s["agent_weights"].get(k, 0.0) for s in step_logs])) for k in keys
            }
            metrics["avg_agent_weights"] = avg_aw

        from tl_trading.dashboard.export import export_dashboard_payload

        dash_path = export_dashboard_payload(
            panel=panel,
            metrics=metrics,
            equity=sim["equity"],
            step_returns=sim["step_returns"],
            turnovers=sim["turnovers"],
            nets=sim["nets"],
            grosses=sim["grosses"],
            weights=sim["weights"],
            step_logs=step_logs,
            symbols=panel["symbols"],
            start=start,
            end=end,
            out_dir=Path(self.cfg.log_dir) / "dashboard",
        )

        summary = {"metrics": metrics, "n_steps": len(step_logs), "dashboard": str(dash_path)}
        path = self.monitor.write_summary(summary)
        logger.info("[Orchestrator] backtest metrics: {}", metrics)
        return {
            "metrics": metrics,
            "equity": sim["equity"],
            "weights": sim["weights"],
            "step_logs": step_logs,
            "report": str(path),
            "dashboard": str(dash_path),
        }
