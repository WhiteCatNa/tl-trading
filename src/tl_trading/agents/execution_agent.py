"""ExecutionAgent — turns approved weights into (paper) orders."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from tl_trading.agents.base import AgentRole, BaseAgent, MessageBus, PortfolioDecision
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.paper.broker import PaperBroker


class ExecutionAgent(BaseAgent):
    role = AgentRole.EXECUTION

    def __init__(
        self,
        cfg: AppConfig,
        bus: MessageBus | None = None,
        dry_run: bool | None = None,
    ) -> None:
        super().__init__(bus=bus)
        self.cfg = cfg
        self.dry_run = cfg.paper.dry_run if dry_run is None else dry_run
        self.broker: PaperBroker | None = None
        self.current_weights: np.ndarray | None = None
        self.equity: float = cfg.backtest.initial_equity
        self.order_log: list[dict[str, Any]] = []
        self.active_symbols: list[SymbolSpec] = list(cfg.symbols)

    def setup(self, context: dict[str, Any]) -> None:
        # Prefer symbols actually present in the feature panel (after smart drop)
        panel_syms = context.get("symbols")
        if panel_syms:
            by_id = {s.okx_id: s for s in self.cfg.symbols}
            self.active_symbols = []
            for sid in panel_syms:
                if sid in by_id:
                    self.active_symbols.append(by_id[sid])
                else:
                    # synthesize from okx id if missing from config
                    base = str(sid).replace("-USDT-SWAP", "")
                    self.active_symbols.append(
                        SymbolSpec(okx_id=str(sid), ccxt_symbol=f"{base}/USDT:USDT")
                    )
        else:
            self.active_symbols = list(self.cfg.symbols)

        self.broker = PaperBroker(self.active_symbols, dry_run=self.dry_run)
        self.equity = float(context.get("initial_equity", self.broker.fetch_equity()))
        n = context.get("n_assets") or len(self.active_symbols)
        self.current_weights = np.zeros(int(n), dtype=np.float64)
        logger.info(
            "[ExecutionAgent] dry_run={} equity={:.2f} n_symbols={}",
            self.dry_run,
            self.equity,
            len(self.active_symbols),
        )

    def execute(self, decision: PortfolioDecision) -> dict[str, Any]:
        assert self.broker is not None and self.current_weights is not None
        if not decision.allowed:
            result = {
                "executed": False,
                "reason": decision.reasons,
                "weights": self.current_weights.tolist(),
            }
            self.publish("execution.skipped", result)
            return result

        target = decision.weights.astype(np.float64).reshape(-1)
        n = len(self.active_symbols)
        if target.shape[0] != n:
            raise ValueError(
                f"weight dim {target.shape[0]} != active symbols {n} "
                f"({[s.okx_id for s in self.active_symbols]})"
            )
        if self.current_weights is None or self.current_weights.shape[0] != n:
            self.current_weights = np.zeros(n, dtype=np.float64)

        turnover = float(np.sum(np.abs(target - self.current_weights)))
        orders = self.broker.rebalance_to_weights(
            target,
            equity=self.equity,
            order_type=self.cfg.paper.order_type,
        )
        self.current_weights = target.copy()
        result = {
            "executed": True,
            "turnover": turnover,
            "weights": target.tolist(),
            "gross": float(np.sum(np.abs(target))),
            "net": float(np.sum(target)),
            "orders": [{k: v for k, v in o.items() if k != "response"} for o in orders],
            "dry_run": self.dry_run,
            "symbols": [s.okx_id for s in self.active_symbols],
        }
        self.order_log.append(result)
        self.publish(
            "execution.filled",
            {"turnover": turnover, "gross": result["gross"], "net": result["net"]},
        )
        return result

    def set_equity(self, equity: float) -> None:
        self.equity = float(equity)
