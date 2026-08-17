"""Multi-agent system smoke tests."""

from __future__ import annotations

import numpy as np

from tl_trading.agents.base import MessageBus, SignalPacket
from tl_trading.agents.meta_agent import MetaAgent
from tl_trading.agents.risk_agent import RiskAgent
from tl_trading.config import AppConfig
from tl_trading.utils.math import project_market_neutral


def _cfg(n: int = 5) -> AppConfig:
    from tl_trading.config import SymbolSpec

    cfg = AppConfig()
    cfg.symbols = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(n)
    ]
    cfg.target_gross = 1.0
    cfg.paper.max_gross = 1.0
    cfg.paper.max_weight = 0.4
    return cfg


def test_meta_blend_neutral():
    cfg = _cfg(6)
    # Explicit multi-agent prior (default Meta prior is pure momentum = MR weight 0)
    meta = MetaAgent(
        cfg,
        adaptive=False,
        prior={"momentum": 0.6, "mean_reversion": 0.4},
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
    )
    meta.setup({})
    n = 6
    s1 = SignalPacket("momentum", scores=np.arange(n, dtype=float), weights=project_market_neutral(np.arange(n, dtype=float)), confidence=1.0)
    s2 = SignalPacket("mean_reversion", scores=-np.arange(n, dtype=float), weights=project_market_neutral(-np.arange(n, dtype=float)), confidence=0.5)
    d = meta.combine({"momentum": s1, "mean_reversion": s2})
    assert abs(d.net) < 1e-7
    assert abs(d.gross - 1.0) < 1e-6
    assert set(d.agent_weights) == {"momentum", "mean_reversion"}
    assert d.agent_weights["momentum"] > d.agent_weights["mean_reversion"]


def test_risk_caps_weights():
    cfg = _cfg(4)
    risk = RiskAgent(cfg)
    risk.setup({"initial_equity": 10_000})
    from tl_trading.agents.base import PortfolioDecision

    raw = np.array([0.8, -0.5, 0.3, -0.6])
    w = project_market_neutral(raw, target_gross=1.0)
    dec = PortfolioDecision(weights=w, gross=1.0, net=float(w.sum()), allowed=True)
    out = risk.filter(dec)
    assert np.all(np.abs(out.weights) <= cfg.paper.max_weight + 1e-8)
    assert out.gross <= cfg.paper.max_gross + 1e-8


def test_meta_three_strategy_cap():
    cfg = _cfg(6)
    meta = MetaAgent(
        cfg,
        adaptive=False,
        prior={"momentum": 0.34, "mean_reversion": 0.33, "volatility": 0.33},
        corr_penalty=0.5,
        rebalance_alpha=1.0,
        min_rebalance_l1=0.0,
    )
    meta.setup({})
    n = 6
    packets = {
        "momentum": SignalPacket("momentum", np.arange(n, dtype=float), project_market_neutral(np.arange(n, dtype=float)), 1.0),
        "mean_reversion": SignalPacket("mean_reversion", -np.arange(n, dtype=float), project_market_neutral(-np.arange(n, dtype=float)), 1.0),
        "volatility": SignalPacket("volatility", np.roll(np.arange(n, dtype=float), 2), project_market_neutral(np.roll(np.arange(n, dtype=float), 2)), 1.0),
    }
    decision = meta.combine(packets)
    assert set(decision.agent_weights) == set(packets)
    assert max(decision.agent_weights.values()) <= 0.40 + 1e-9
    assert abs(sum(decision.agent_weights.values()) - 1.0) < 1e-9

    bus = MessageBus()
    seen = []
    bus.subscribe("test.topic", lambda m: seen.append(m.payload))
    from tl_trading.agents.base import AgentMessage

    bus.publish(AgentMessage(sender="x", topic="test.topic", payload={"a": 1}))
    assert seen == [{"a": 1}]
