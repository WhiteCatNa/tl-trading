"""Canonical transition and OOS coverage contracts."""

from __future__ import annotations

import numpy as np

from tl_trading.backtest.engine import portfolio_transition, run_backtest_weights
from tl_trading.research.provenance import validate_panel_coverage


def test_portfolio_transition_charges_each_cost_once():
    row = portfolio_transition(
        np.array([0.0, 0.0]),
        np.array([0.5, -0.5]),
        np.array([0.02, 0.01]),
        1_000.0,
        fee_bps=5.0,
        slippage_bps=2.0,
    )
    # Gross PnL=.005; L1 entry turnover=1.0; costs=.0005 + .0002.
    assert abs(row["gross_pnl"] - 0.005) < 1e-12
    assert abs(row["fee_cost"] - 0.0005) < 1e-12
    assert abs(row["slippage_cost"] - 0.0002) < 1e-12
    assert abs(row["step_return"] - 0.0043) < 1e-12
    assert abs(row["equity"] - 1_004.3) < 1e-10


def test_backtest_wrapper_exposes_canonical_cost_ledger():
    result = run_backtest_weights(
        weights=np.array([[0.5, -0.5], [0.5, -0.5]]),
        returns=np.zeros((2, 2)),
        fee_bps=5.0,
        slippage_bps=2.0,
        initial_equity=1_000.0,
        project=False,
    )
    np.testing.assert_allclose(result["turnovers"], [1.0, 0.0])
    np.testing.assert_allclose(result["fee_costs"], [0.0005, 0.0])
    np.testing.assert_allclose(result["slippage_costs"], [0.0002, 0.0])


def test_coverage_requires_real_three_year_timestamp_span():
    timestamps = np.array(
        ["2024-01-01T00:00:00Z", "2025-07-01T00:00:00Z", "2027-01-01T00:00:00Z"]
    )
    panel = {
        "features": np.ones((3, 2, 1)),
        "returns": np.zeros((3, 2)),
        "timestamps": timestamps,
    }
    coverage = validate_panel_coverage(panel, required_days=1095, timeframe="1D")
    assert coverage.sufficient_horizon
    assert coverage.valid


def test_coverage_accepts_nonzero_terminal_return_after_dropped_stub():
    timestamps = np.array(
        ["2024-01-01T00:00:00Z", "2025-07-01T00:00:00Z", "2027-01-01T00:00:00Z"]
    )
    panel = {
        "features": np.ones((3, 2, 1)),
        "returns": np.array([[0.01, -0.01], [0.02, 0.0], [0.03, -0.02]]),
        "timestamps": timestamps,
    }
    coverage = validate_panel_coverage(panel, required_days=1095, timeframe="1D")
    assert coverage.valid
    assert coverage.has_terminal_return


def test_coverage_required_days_is_independent_of_gap_count_below_cap():
    ts = np.datetime64("2021-01-01") + np.arange(1826).astype("timedelta64[D]")
    # punch a 3-hour hole on a 1H series would need hourly stamps; 1D ignores gap rule
    panel = {
        "features": np.ones((1826, 2, 1)),
        "returns": np.zeros((1826, 2)),
        "timestamps": ts,
    }
    coverage = validate_panel_coverage(panel, required_days=1825, timeframe="1D")
    assert coverage.sufficient_horizon
    assert coverage.valid


def test_coverage_rejects_short_or_missing_timestamp_panel():
    panel = {"features": np.ones((3, 2, 1)), "returns": np.zeros((3, 2))}
    coverage = validate_panel_coverage(panel, required_days=1095)
    assert not coverage.valid
    assert not coverage.sufficient_horizon
    assert any("timestamps" in reason or "horizon" in reason for reason in coverage.reasons)


def test_coverage_allows_few_1h_gaps():
    a = np.datetime64("2024-01-01") + np.arange(100).astype("timedelta64[h]")
    b = np.datetime64("2024-01-01") + np.arange(103, 200).astype("timedelta64[h]")
    ts = np.concatenate([a, b])
    n = int(ts.size)
    panel = {
        "features": np.ones((n, 2, 1)),
        "returns": np.zeros((n, 2)),
        "timestamps": ts,
    }
    coverage = validate_panel_coverage(panel, required_days=1, timeframe="1H")
    assert coverage.gaps_over_two_bars >= 1
    assert coverage.valid
