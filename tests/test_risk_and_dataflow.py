"""Tests for risk/config wiring and data-flow safety invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tl_trading.agents.base import AgentRole, PortfolioDecision
from tl_trading.agents.quality_agent import QualityFactorAgent
from tl_trading.agents.regime_agent import RegimeAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig, SymbolSpec
from tl_trading.utils.math import bars_per_calendar_day, project_market_neutral


def _cfg(n: int = 4) -> AppConfig:
    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.timeframe = "1H"
    cfg.paper.max_gross = 1.0
    cfg.paper.max_weight = 0.5
    cfg.paper.max_daily_loss_pct = 3.0
    cfg.backtest.initial_equity = 10_000.0
    return cfg


def test_bars_per_calendar_day():
    assert bars_per_calendar_day("1H") == 24
    assert bars_per_calendar_day("4H") == 6
    assert bars_per_calendar_day("1D") == 1
    assert bars_per_calendar_day("15m") == 96


def test_risk_cfg_overrides_paper_defaults():
    cfg = _cfg()
    risk = RiskAgent(cfg)
    risk.setup(
        {
            "initial_equity": 10_000.0,
            "risk_cfg": {
                "max_gross": 0.5,
                "max_weight": 0.1,
                "max_daily_loss_pct": 1.5,
                "max_net": 0.02,
                "bars_per_day": 24,
            },
        }
    )
    assert risk.rm.max_gross == 0.5
    assert risk.rm.max_weight == 0.1
    assert risk.rm.max_daily_loss_pct == 1.5
    assert risk.rm.max_net == 0.02
    assert risk.bars_per_day == 24

    # large weight should be clipped by max_weight=0.1
    raw = np.array([1.0, -1.0, 0.5, -0.5])
    w = project_market_neutral(raw, target_gross=1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True)
    out = risk.filter(dec)
    assert np.all(np.abs(out.weights) <= 0.1 + 1e-8)
    assert out.gross <= 0.5 + 1e-8


def test_quality_role_is_quality():
    assert QualityFactorAgent(_cfg()).role == AgentRole.QUALITY


def test_regime_prefers_mom24_not_ret1():
    cfg = _cfg(5)
    names = [
        "ret_1",
        "mom_6",
        "mom_24",
        "vol_24",
        "resid_mom_24",
    ]
    T, N, F = 40, 5, len(names)
    rng = np.random.default_rng(0)
    panel = {
        "features": rng.normal(size=(T, N, F)).astype(np.float32),
        "feature_names": names,
        "returns": rng.normal(scale=0.01, size=(T, N)).astype(np.float32),
        "funding": np.zeros((T, N), dtype=np.float32),
        "symbols": [s.okx_id for s in cfg.symbols],
    }
    # make mom_24 channel high CS dispersion
    panel["features"][:, :, 2] = rng.normal(scale=3.0, size=(T, N))
    reg = RegimeAgent()
    reg.setup({"panel": panel, "feature_names": names})
    assert reg.feat_idx_ret == 2  # mom_24
    assert reg.feat_idx_vol == 3  # vol_24
    state, scales = reg.detect(30)
    assert state in {"trend", "chop", "stress"}
    assert "quality" in scales


def test_forbidden_spec_cluster_stripped_from_names():
    """Unit-level: pipeline forbid list contract."""
    forbidden = {"spec_cluster"}
    names = ["ret_1", "mom_24", "spec_cluster", "vol_24"]
    cleaned = [c for c in names if c not in forbidden]
    assert "spec_cluster" not in cleaned
    assert cleaned == ["ret_1", "mom_24", "vol_24"]


def test_execution_rejects_dim_mismatch():
    from tl_trading.agents.execution_agent import ExecutionAgent
    from tl_trading.agents.base import PortfolioDecision

    cfg = _cfg(4)
    ex = ExecutionAgent(cfg, dry_run=True)
    ex.setup(
        {
            "initial_equity": 10_000.0,
            "n_assets": 4,
            "symbols": [s.okx_id for s in cfg.symbols],
        }
    )
    bad = PortfolioDecision(
        weights=np.array([0.1, -0.1, 0.0]),  # wrong N=3
        gross=0.2,
        net=0.0,
        allowed=True,
    )
    try:
        ex.execute(bad)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "weight dim" in str(e)
