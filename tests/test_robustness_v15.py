"""v1.5 robustness: risk step_ret poison, contracts_to_weights equity, empty filter."""

from __future__ import annotations

import numpy as np

from tl_trading.agents.base import PortfolioDecision
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.paper.broker import PaperBroker
from tl_trading.utils.math import bars_per_calendar_day, project_market_neutral


def _cfg(n: int = 4) -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.timeframe = "1H"
    cfg.backtest.initial_equity = 1_000.0
    return cfg


def test_on_step_return_ignores_nan_inf():
    risk = RiskAgent(_cfg())
    risk.setup({"initial_equity": 1_000.0})
    risk.sync_equity(1_000.0)
    risk.on_step_return(float("nan"))
    assert risk.state.equity == 1_000.0
    risk.on_step_return(float("inf"))
    assert risk.state.equity == 1_000.0
    risk.on_step_return(0.01)
    assert abs(risk.state.equity - 1_010.0) < 1e-9


def test_on_step_return_ignores_absurd_bar():
    risk = RiskAgent(_cfg())
    risk.setup({"initial_equity": 1_000.0})
    risk.sync_equity(1_000.0)
    risk.on_step_return(50.0)  # 5000% — not a 1H return
    assert risk.state.equity == 1_000.0


def test_contracts_to_weights_zero_equity():
    br = PaperBroker(
        [SymbolSpec(okx_id="BTC-USDT-SWAP", ccxt_symbol="BTC/USDT:USDT")],
        dry_run=True,
    )
    br._has_keys = False
    w = br.contracts_to_weights(
        {"BTC-USDT-SWAP": 1.0},
        equity=0.0,
        prices={"BTC/USDT:USDT": 50_000.0},
    )
    assert np.all(w == 0.0)
    w2 = br.contracts_to_weights(
        {"BTC-USDT-SWAP": 1.0},
        equity=float("nan"),
        prices={"BTC/USDT:USDT": 50_000.0},
    )
    assert np.all(w2 == 0.0)


def test_contracts_to_weights_valid():
    br = PaperBroker(
        [SymbolSpec(okx_id="BTC-USDT-SWAP", ccxt_symbol="BTC/USDT:USDT")],
        dry_run=True,
    )
    br._has_keys = False
    br._contract_size = lambda s: 0.01  # type: ignore[method-assign]
    w = br.contracts_to_weights(
        {"BTC-USDT-SWAP": 2.0},
        equity=10_000.0,
        prices={"BTC/USDT:USDT": 50_000.0},
    )
    # 2 * 0.01 * 50000 / 10000 = 0.1
    assert abs(float(w[0]) - 0.1) < 1e-9


def test_risk_filter_empty_weights_not_allowed():
    risk = RiskAgent(_cfg())
    risk.setup({"initial_equity": 1_000.0})
    out = risk.filter(PortfolioDecision(weights=np.array([]), gross=0.0, net=0.0, allowed=True))
    assert out.allowed is False
    assert "empty" in " ".join(out.reasons).lower()


def test_bars_per_calendar_day_empty_and_weird():
    assert bars_per_calendar_day("") == 24
    assert bars_per_calendar_day("1H") == 24
    assert bars_per_calendar_day("15m") == 96
    assert bars_per_calendar_day("weird") == 24
    assert bars_per_calendar_day("7H") == 3
