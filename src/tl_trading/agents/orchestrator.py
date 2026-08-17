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
from tl_trading.agents.volatility_agent import VolatilityAgent
from tl_trading.backtest.engine import portfolio_transition, run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import AppConfig
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.math import project_market_neutral
from tl_trading.research.journal import DecisionJournal


@dataclass
class SystemConfig:
    """Defaults match the cost-aware book (α=0.18 · gate=0.20).

    YAML is the source of truth for which signal agents are on. All CLI/API
    entry points must build this via ``system_from_yaml`` so flags cannot drift.
    """

    enable_momentum: bool = True
    enable_mean_reversion: bool = False
    enable_funding: bool = False
    enable_volatility: bool = False
    enable_quality: bool = False
    enable_rl: bool = False
    enable_regime: bool = True
    adaptive_meta: bool = True
    agent_prior: dict[str, float] | None = None
    vol_target: float | None = None
    model_path: str | None = None
    rebuild_features: bool = False
    refresh_data: bool = False
    corr_penalty: float = 0.0
    meta_shrink: float = 0.0
    # Cost control under fee 5 + slip 2 (goal scan optimal)
    rebalance_alpha: float = 0.18
    min_rebalance_l1: float = 0.20
    dynamic_mix: bool = False
    dyn_window: int = 72
    dyn_temperature: float = 4.0

    def declared_signal_names(self) -> list[str]:
        mapping = (
            ("momentum", self.enable_momentum),
            ("mean_reversion", self.enable_mean_reversion),
            ("funding", self.enable_funding),
            ("volatility", self.enable_volatility),
            ("quality", self.enable_quality),
            ("rl", self.enable_rl),
        )
        return [name for name, on in mapping if on]


def _system_section(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw or {}
    if "system" in raw:
        return dict(raw.get("system") or {})
    return dict(raw)


def system_from_yaml(
    raw: dict[str, Any] | None = None,
    *,
    no_rl: bool = False,
    no_adaptive: bool = False,
    model_path: str | None = None,
    rebuild_features: bool | None = None,
    refresh_data: bool | None = None,
    require_model_for_rl: bool = False,
) -> SystemConfig:
    """Parse agents.yaml (or a system dict) into SystemConfig.

    ``raw`` may be the full file ``{system, risk, ...}`` or the ``system`` block.
    """
    sys_raw = _system_section(raw)
    enable_rl = bool(sys_raw.get("enable_rl", False)) and not no_rl
    path = model_path if model_path is not None else sys_raw.get("model_path")
    if require_model_for_rl and not path:
        enable_rl = False
    rebuild = bool(sys_raw.get("rebuild_features", False))
    if rebuild_features:
        rebuild = True
    refresh = bool(sys_raw.get("refresh_data", False))
    if refresh_data:
        refresh = True
    vol_target = sys_raw.get("vol_target")
    if vol_target is not None:
        try:
            vol_target = float(vol_target)
        except (TypeError, ValueError):
            vol_target = None
    prior = sys_raw.get("agent_prior")
    if prior is not None:
        prior = {str(k): float(v) for k, v in dict(prior).items()}
    return SystemConfig(
        enable_momentum=bool(sys_raw.get("enable_momentum", True)),
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", False)),
        enable_funding=bool(sys_raw.get("enable_funding", False)),
        enable_volatility=bool(sys_raw.get("enable_volatility", False)),
        enable_quality=bool(sys_raw.get("enable_quality", False)),
        enable_rl=enable_rl,
        enable_regime=bool(sys_raw.get("enable_regime", True)),
        adaptive_meta=bool(sys_raw.get("adaptive_meta", True)) and not no_adaptive,
        agent_prior=prior,
        vol_target=vol_target,
        model_path=str(path) if path else None,
        rebuild_features=rebuild,
        refresh_data=refresh,
        corr_penalty=float(sys_raw.get("corr_penalty", 0.0) or 0.0),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.0) or 0.0),
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18) or 0.18),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.20) or 0.20),
        dynamic_mix=bool(sys_raw.get("dynamic_mix", False)),
        dyn_window=int(sys_raw.get("dyn_window", 72) or 72),
        dyn_temperature=float(sys_raw.get("dyn_temperature", 4.0) or 4.0),
    )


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
        if self.system.enable_volatility:
            self.signal_agents["volatility"] = VolatilityAgent(cfg, bus=self.bus)
        if getattr(self.system, "enable_quality", False):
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
            rebalance_alpha=getattr(self.system, "rebalance_alpha", 0.18),
            min_rebalance_l1=getattr(self.system, "min_rebalance_l1", 0.20),
            dynamic_mix=getattr(self.system, "dynamic_mix", False),
            dyn_window=int(getattr(self.system, "dyn_window", 72)),
            dyn_temperature=float(getattr(self.system, "dyn_temperature", 4.0)),
        )
        self.regime = RegimeAgent(bus=self.bus) if self.system.enable_regime else None
        self.risk = RiskAgent(cfg, bus=self.bus)
        self.execution = ExecutionAgent(cfg, bus=self.bus, dry_run=dry_run)

        self._context: dict[str, Any] = {}
        self._ready = False
        self._trace: list[dict[str, Any]] = []
        self.journal = DecisionJournal(Path(cfg.log_dir) / "journal" / "decisions.jsonl")
        self.journal_enabled: bool = True

    def setup(self, *, offline_execution: bool = False) -> dict[str, Any]:
        """Wire agents. offline_execution=True: no broker/network (research backtest)."""
        ctx: dict[str, Any] = {
            "rebuild_features": False if offline_execution else self.system.rebuild_features,
            "refresh_data": False if offline_execution else self.system.refresh_data,
            "initial_equity": self.cfg.backtest.initial_equity,
            "agent_prior": self.system.agent_prior or {},
            "vol_target": self.system.vol_target,
            "n_assets": self.cfg.n_assets,
            "corr_penalty": self.system.corr_penalty,
            "meta_shrink": self.system.meta_shrink,
            "rebalance_alpha": getattr(self.system, "rebalance_alpha", 0.18),
            "min_rebalance_l1": getattr(self.system, "min_rebalance_l1", 0.20),
            "dynamic_mix": getattr(self.system, "dynamic_mix", False),
            "dyn_window": getattr(self.system, "dyn_window", 72),
            "dyn_temperature": getattr(self.system, "dyn_temperature", 4.0),
            "risk_cfg": self.risk_cfg,
            # Research path must never open OKX sockets during setup
            "offline_execution": bool(offline_execution),
        }
        self.monitor.setup(ctx)

        if offline_execution and (self.system.refresh_data or self.system.rebuild_features):
            logger.warning(
                "[Orchestrator] offline setup suppressed refresh_data/rebuild_features; "
                "using only the prebuilt panel"
            )

        # Data + features
        if ctx["refresh_data"]:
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
            "[Orchestrator] ready | agents={} | regime={} | offline={} | panel T={}",
            list(self.signal_agents.keys()),
            self.regime is not None,
            offline_execution,
            panel["features"].shape[0],
        )
        return ctx

    def step(self, t: int) -> dict[str, Any]:
        """One bar: regime → signals → meta → risk → execute."""
        if not self._ready:
            self.setup()
        panel = self._context["panel"]
        T = int(panel["features"].shape[0])
        if t < 0 or t >= T:
            z = np.zeros(int(panel["features"].shape[1]), dtype=np.float64)
            return {
                "t": t,
                "regime": "n/a",
                "decision": {
                    "weights": z.tolist(),
                    "gross": 0.0,
                    "net": 0.0,
                    "allowed": False,
                    "reasons": [f"t={t} out of range [0,{T})"],
                    "agent_weights": {},
                },
                "fill": {"executed": False, "ok": False, "status": "bad_t", "message": "bar index OOB"},
                "attribution": {},
                "agent_weights": {},
            }
        regime_state = "n/a"
        if self.regime is not None:
            regime_state, scales = self.regime.detect(t)
            self.meta.set_regime_scales(scales)

        signals = {}
        for name, agent in self.signal_agents.items():
            if not getattr(agent, "enabled", True):
                continue
            try:
                pkt = agent.generate(t)
                signals[name] = pkt
            except Exception as e:  # noqa: BLE001 — one bad agent must not kill bar
                logger.exception("[Orchestrator] signal {} failed at t={}: {}", name, t, e)
                n = int(panel["features"].shape[1])
                z = np.zeros(n, dtype=np.float64)
                from tl_trading.agents.base import SignalPacket

                signals[name] = SignalPacket(
                    agent=name, scores=z, weights=z, confidence=0.0, meta={"error": str(e)}
                )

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
        if self.journal_enabled:
            try:
                self.journal.from_step(
                    t=t,
                    regime=regime_state,
                    decision=decision.to_dict(),
                    fill=fill if isinstance(fill, dict) else None,
                    attribution=attr,
                    symbols=list(self._context.get("symbols") or panel.get("symbols") or []),
                    mode="step",
                )
            except Exception as e:  # noqa: BLE001 — journal must never break trading path
                logger.debug("[Orchestrator] journal append skipped: {}", e)
        return row

    def _meta_prev_from_book(self, book: np.ndarray) -> np.ndarray:
        """Map exchange (risk-scaled) weights → meta continuity state at strategy gross."""
        b = np.asarray(book, dtype=np.float64).reshape(-1)
        if float(np.sum(np.abs(b))) < 1e-12:
            return b.copy()
        return project_market_neutral(b, target_gross=float(self.cfg.target_gross))

    def run_live_once(self) -> dict[str, Any]:
        """Use last bar of panel as 'now' (paper/dry-run/demo)."""
        if not self._ready:
            self.setup()
        # Sync equity + actual holdings so alpha-gate and delta rebalance see real book.
        try:
            broker = self.execution.broker
            if broker is not None:
                eq = float(broker.fetch_equity())
                if eq > 0 and np.isfinite(eq):
                    self.execution.set_equity(eq)
                    self.risk.sync_equity(eq)
                book = self.execution.sync_book_from_exchange()
                if book is not None:
                    # Seed meta composition from live book, but re-project to strategy
                    # target_gross. Seeding raw risk-scaled book (e.g. gross 0.4) made
                    # smooth+project always re-inflate to 1.0 → L1 thrash vs Risk caps.
                    self.meta._prev_weights = self._meta_prev_from_book(book)
        except Exception as e:
            logger.debug("[Orchestrator] equity/book sync skipped: {}", e)
        t = self._context["panel"]["features"].shape[0] - 1
        result = self.step(t)
        # attach notionals if risk computed them
        try:
            result["notionals"] = dict(getattr(self.risk, "_last_notionals", {}) or {})
        except Exception:
            result["notionals"] = {}
        try:
            result["exchange_positions"] = (
                self.execution.broker.fetch_positions_contracts()
                if self.execution.broker is not None
                else {}
            )
        except Exception:
            result["exchange_positions"] = {}
        # surface reconcile / aligned from fill
        fill = result.get("fill") or {}
        result["aligned"] = bool(fill.get("aligned"))
        result["reconcile"] = fill.get("reconcile") or {}
        open_pos = {
            k: v
            for k, v in (result.get("exchange_positions") or {}).items()
            if abs(float(v)) > 1e-8
        }
        self.monitor.write_summary(
            {
                "mode": "live_once",
                "t": t,
                "decision": result["decision"],
                "fill": {k: v for k, v in fill.items() if k != "orders"},
                "agent_weights": result["agent_weights"],
                "notionals": result.get("notionals"),
                "exchange_positions": open_pos,
                "aligned": result.get("aligned"),
                "reconcile": {
                    "aligned": (result.get("reconcile") or {}).get("aligned"),
                    "rounds": (result.get("reconcile") or {}).get("rounds"),
                    "misaligned": (result.get("reconcile") or {}).get("misaligned"),
                    "errors": (result.get("reconcile") or {}).get("errors"),
                },
            }
        )
        return result

    def run_backtest(
        self,
        start: int | None = None,
        end: int | None = None,
        split: str = "test",
    ) -> dict[str, Any]:
        """Roll multi-agent policy over a historical window.

        Correct offline semantics:
          - setup with offline_execution so ExecutionAgent never opens OKX
          - re-assert offline before the bar loop
        """
        if not self._ready:
            self.setup(offline_execution=True)
        else:
            # Already set up for live: force offline for research path
            self.execution.offline = True
            self.execution.broker = None
            if self._context is not None:
                self._context["offline_execution"] = True
        # Backtest must never hit network (ticker spam)
        self.execution.offline = True
        self.execution.broker = None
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
        if start >= end:
            logger.warning(
                "[Orchestrator] empty backtest window start={} end={} T={} split={}",
                start,
                end,
                t_all,
                split,
            )
            empty_metrics = {
                "n_steps": 0,
                "total_return": 0.0,
                "sharpe": 0.0,
                "max_drawdown": 0.0,
                "start": start,
                "end": end,
                "split": split,
                "agents": list(self.signal_agents.keys()),
                "mode": "multi_agent",
                "empty_window": True,
            }
            return {
                "metrics": empty_metrics,
                "equity": np.array([self.cfg.backtest.initial_equity], dtype=np.float64),
                "weights": np.zeros((0, panel["features"].shape[1])),
                "step_logs": [],
                "report": "",
                "dashboard": "",
            }

        # reset stateful agents
        if "rl" in self.signal_agents:
            self.signal_agents["rl"].reset_episode()
        self.risk.setup(self._context)
        self.meta.reset_state()
        self._trace = []
        # Backtest writes many bars; keep journal off for speed unless explicitly enabled
        prev_journal = self.journal_enabled
        self.journal_enabled = bool(self._context.get("journal_backtest", False))
        n = panel["features"].shape[1]
        self.execution.current_weights = np.zeros(n, dtype=np.float64)
        self.execution.equity = self.cfg.backtest.initial_equity
        self.execution.offline = True
        self.execution.broker = None
        self.execution.equity = self.cfg.backtest.initial_equity

        weight_rows = []
        step_logs = []
        previous = np.zeros(n, dtype=np.float64)
        ledger_equity = float(self.cfg.backtest.initial_equity)
        for t in range(start, end):
            out = self.step(t)
            w = np.asarray(out["decision"]["weights"], dtype=np.float64)
            w = np.where(np.isfinite(w), w, 0.0)
            weight_rows.append(w)
            funding = None
            if getattr(self.cfg.features, "use_funding", False) and getattr(
                self.cfg.env, "use_funding_pnl", False
            ):
                funding = panel["funding"][t]
            row = portfolio_transition(
                previous,
                w,
                panel["returns"][t],
                ledger_equity,
                funding=funding,
                fee_bps=self.cfg.backtest.fee_bps,
                slippage_bps=self.cfg.backtest.slippage_bps,
            )
            ledger_equity = float(row["equity"])
            previous = row["weights"]
            self.risk.on_step_return(float(row["step_return"]))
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
        self.journal_enabled = prev_journal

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

        from tl_trading.backtest.attribution import per_symbol_stats, trade_history_from_weights
        from tl_trading.dashboard.export import export_dashboard_payload

        try:
            per_sym = per_symbol_stats(
                sim["weights"],
                panel["returns"][start:end],
                list(panel["symbols"]),
                fee_bps=self.cfg.backtest.fee_bps,
                slippage_bps=self.cfg.backtest.slippage_bps,
            )
        except Exception as e:
            logger.exception("per_symbol_stats failed: {}", e)
            per_sym = []
        try:
            ts = panel.get("timestamps")
            ts_list = [str(ts[i]) for i in range(start, end)] if ts is not None else None
            trades = trade_history_from_weights(
                sim["weights"], panel["returns"][start:end], list(panel["symbols"]), timestamps=ts_list
            )
        except Exception as e:
            logger.exception("trade_history_from_weights failed: {}", e)
            trades = []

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
            per_symbol=per_sym,
            trade_history=trades,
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
