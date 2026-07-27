"""v1.4 robustness: single_split bounds, zero equity budget, broker equity/dim."""

from __future__ import annotations

import numpy as np
import pytest

from tl_trading.config import SymbolSpec
from tl_trading.paper.broker import PaperBroker
from tl_trading.paper.position_budget import PositionBudget, apply_position_budget
from tl_trading.train.walk_forward import expanding_oos_windows, single_split
from tl_trading.utils.math import project_market_neutral


def test_single_split_invariant_all_sizes():
    for n in [0, 1, 2, 5, 20, 50, 100, 200, 1000, 9631]:
        sp = single_split(n, 0.8, 0.1)
        assert 0 <= sp.train_end <= sp.val_end <= sp.test_end == max(n, 0)
        if n > 0:
            assert sp.test_end == n


def test_single_split_smoke_panels_usable():
    """Orchestrator uses start=val_end, end=test_end-1 — must not invert."""
    for n in [30, 50, 100]:
        sp = single_split(n, 0.8, 0.1)
        start, end = sp.val_end, sp.test_end - 1
        assert start <= end + 1  # end exclusive-ish; at least non-inverted when end inclusive
        assert sp.train_end <= sp.val_end <= n


def test_expanding_oos_rejects_tiny():
    assert expanding_oos_windows(50, 4, 0.08, 800) == []
    assert expanding_oos_windows(0, 4, 0.08, 800) == []


def test_budget_nonpositive_equity_flattens():
    w = project_market_neutral(np.array([1.0, 0.5, -0.5, -1.0]), 1.0)
    budget = PositionBudget(max_gross=1.0, max_weight=0.3, max_name_notional=500.0)
    z0 = apply_position_budget(w, equity=0.0, budget=budget)
    zn = apply_position_budget(w, equity=-100.0, budget=budget)
    znan = apply_position_budget(w, equity=float("nan"), budget=budget)
    assert np.all(z0 == 0.0)
    assert np.all(zn == 0.0)
    assert np.all(znan == 0.0)


def test_broker_live_rejects_bad_equity():
    syms = [SymbolSpec(okx_id="BTC-USDT-SWAP", ccxt_symbol="BTC/USDT:USDT")]
    br = PaperBroker(syms, dry_run=False)
    br._has_keys = True  # pretend keys so we hit equity check not keys-missing
    with pytest.raises(RuntimeError, match="invalid equity"):
        br.rebalance_to_weights(np.array([0.1]), equity=float("nan"))


def test_broker_dry_run_pads_weight_dim():
    syms = [
        SymbolSpec(okx_id=f"C{i}-USDT-SWAP", ccxt_symbol=f"C{i}/USDT:USDT") for i in range(3)
    ]
    br = PaperBroker(syms, dry_run=True)
    br._has_keys = False
    # N=2 weights for 3 symbols — should not crash
    orders = br.rebalance_to_weights(np.array([0.2, -0.2]), equity=1_000.0)
    assert isinstance(orders, list)
    assert len(orders) == 3


def test_broker_empty_symbols():
    br = PaperBroker([], dry_run=True)
    assert br.rebalance_to_weights(np.array([0.1]), equity=1000.0) == []
