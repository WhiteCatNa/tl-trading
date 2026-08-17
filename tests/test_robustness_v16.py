"""v1.6 robustness: metrics NaN, safe_conf, set_equity, risk manager finite checks."""

from __future__ import annotations

import numpy as np

from tl_trading.agents.execution_agent import ExecutionAgent
from tl_trading.agents.signals import MomentumAgent, _safe_conf
from tl_trading.backtest.metrics import compute_metrics, max_drawdown, sharpe, sortino
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.paper.risk import RiskManager, RiskState


def test_max_drawdown_nan_and_empty():
    assert max_drawdown(np.array([])) == 0.0
    assert max_drawdown(np.array([1.0, np.nan, 1.1])) == 0.0 or max_drawdown(
        np.array([1.0, np.nan, 0.9])
    ) >= 0.0
    # path 1.0 -> 0.8 after dropping nan mid
    mdd = max_drawdown(np.array([1.0, np.nan, 0.8]))
    assert np.isfinite(mdd) and mdd > 0


def test_sharpe_sortino_nan_safe():
    assert sharpe(np.array([]), 365 * 24) == 0.0
    assert np.isfinite(sharpe(np.array([0.01, np.nan, -0.01]), 365 * 24))
    assert sortino(np.array([0.01, np.nan, -0.02]), 365 * 24) == sortino(
        np.array([0.01, -0.02]), 365 * 24
    ) or np.isfinite(sortino(np.array([0.01, np.nan, -0.02]), 365 * 24))


def test_sharpe_supports_risk_free_rate():
    raw = sharpe(np.array([0.001, 0.002, 0.0005]), 252, risk_free_rate=0.03)
    assert raw > 0.0


def test_kelly_is_capped():
    rm = RiskManager(kelly_cap_pct=2.0)
    assert rm.kelly_fraction(0.9, 2.0) <= 2.0

    m = compute_metrics(
        equity=np.array([10_000.0, np.nan, 10_100.0]),
        step_returns=np.array([0.01, np.nan, 0.0]),
        turnovers=np.array([0.1, 0.1, 0.1]),
        nets=np.array([0.0, 0.0, 0.0]),
        grosses=np.array([1.0, 1.0, 1.0]),
    )
    assert np.isfinite(m["total_return"])
    assert np.isfinite(m["sharpe"])
    assert np.isfinite(m["max_drawdown"])
    assert np.isfinite(m["final_equity"])


def test_safe_conf_never_nan():
    assert _safe_conf(np.array([np.nan, np.nan])) == 0.05
    assert _safe_conf(np.array([])) == 0.05
    c = _safe_conf(np.array([1.0, 2.0, 3.0]))
    assert 0.05 <= c <= 1.0 and np.isfinite(c)


def test_momentum_nan_bar_finite_confidence():
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(4)
    ]
    cfg.target_gross = 1.0
    mom = MomentumAgent(cfg)
    T, N, F = 8, 4, 3
    feat = np.random.default_rng(0).normal(size=(T, N, F)).astype(np.float32)
    feat[3, :, 0] = np.nan
    panel = {
        "features": feat,
        "feature_names": ["ir_mom_24", "mom_24", "vol_24"],
        "returns": np.zeros((T, N), np.float32),
        "funding": np.zeros((T, N), np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
    }
    mom.setup({"panel": panel, "feature_names": panel["feature_names"]})
    pkt = mom.generate(3)
    assert np.all(np.isfinite(pkt.weights))
    assert np.isfinite(pkt.confidence)


def test_set_equity_rejects_bad():
    cfg = AppConfig()
    cfg.symbols = [SymbolSpec(okx_id="BTC-USDT-SWAP", ccxt_symbol="BTC/USDT:USDT")]
    ex = ExecutionAgent(cfg, dry_run=True)
    ex.equity = 5_000.0
    ex.set_equity(float("nan"))
    assert ex.equity == 5_000.0
    ex.set_equity(-1.0)
    assert ex.equity == 5_000.0
    ex.set_equity(6_000.0)
    assert ex.equity == 6_000.0



def test_metrics_reports_cagr_from_observed_periods():
    from tl_trading.backtest.metrics import compute_metrics
    from tl_trading.utils.math import annualize_factor

    n = int(annualize_factor("1H"))
    metrics = compute_metrics(
        equity=np.array([100.0, 110.0]),
        step_returns=np.zeros(n),
        turnovers=np.zeros(n),
        nets=np.zeros(n),
        grosses=np.ones(n),
        timeframe="1H",
    )
    assert abs(metrics["years_observed"] - 1.0) < 1e-12
    assert abs(metrics["annualized_return"] - 0.10) < 1e-12
    assert metrics["cagr"] == metrics["annualized_return"]


def test_confirmed_execution_blocks_when_readiness_fails():
    from tl_trading.agents.base import PortfolioDecision
    from tl_trading.agents.execution_agent import ExecutionAgent

    class FailingBroker:
        def verify_order_readiness(self):
            raise RuntimeError("account read timeout")

    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT")
        for i in range(2)
    ]
    ex = ExecutionAgent(cfg, dry_run=False)
    ex.setup({"initial_equity": 1_000.0, "n_assets": 2, "offline_execution": True})
    ex.offline = False
    ex.broker = FailingBroker()  # type: ignore[assignment]
    decision = PortfolioDecision(
        weights=np.array([0.2, -0.2]), gross=0.4, net=0.0, allowed=True
    )
    result = ex.execute(decision)
    assert result["status"] == "safety_blocked"
    assert result["executed"] is False
    assert "account read timeout" in result["message"]


def test_risk_manager_nan_equity_blocks():
    rm = RiskManager(max_gross=1.0, max_weight=0.5, max_daily_loss_pct=3.0, max_net=0.1)
    st = RiskState(day_start_equity=1_000.0, equity=float("nan"))
    reasons = rm.check_daily_loss(st)
    assert any("non-finite" in r for r in reasons)
    ok, rs = rm.allow_trade(st, np.array([0.1, -0.1]))
    assert ok is False
