"""Offline panel coverage and provenance checks for research/release audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


TIMING_CONTRACT = "features[t] through close[t]; approved target earns returns[t] next-bar label"

# 1H panels may miss a handful of hours around exchange outages. Fail closed
# only when gap events exceed roughly one trading day.
MAX_ALLOWED_GAP_EVENTS = 24


@dataclass(frozen=True)
class PanelCoverage:
    timestamp_source: str
    first_timestamp: str | None
    last_timestamp: str | None
    usable_days: float
    required_days: int
    rows: int
    assets: int
    features: int
    valid_feature_rows: int
    has_terminal_return: bool
    gaps_over_two_bars: int
    sufficient_horizon: bool
    valid: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_panel_coverage(
    panel: dict[str, Any],
    *,
    required_days: int = 1095,
    timeframe: str = "1H",
) -> PanelCoverage:
    """Validate actual panel timestamps; row count alone is not coverage evidence."""
    features = np.asarray(panel.get("features"))
    returns = np.asarray(panel.get("returns"))
    timestamps = panel.get("timestamps")
    rows = int(features.shape[0]) if features.ndim == 3 else 0
    assets = int(features.shape[1]) if features.ndim == 3 else 0
    feature_count = int(features.shape[2]) if features.ndim == 3 else 0
    reasons: list[str] = []
    if rows < 2 or returns.shape != (rows, assets):
        reasons.append("invalid feature/return panel shapes")

    valid_feature_rows = int(np.sum(np.isfinite(features).all(axis=(1, 2)))) if rows else 0
    if valid_feature_rows < rows:
        reasons.append("panel contains non-finite feature rows")

    ts: pd.DatetimeIndex | None = None
    source = "missing"
    if timestamps is not None:
        try:
            parsed = pd.to_datetime(np.asarray(timestamps).reshape(-1), utc=True, errors="coerce")
            if len(parsed) == rows and not parsed.isna().any():
                ts = pd.DatetimeIndex(parsed)
                source = "panel.timestamps"
            else:
                reasons.append("timestamps missing, malformed, or wrong length")
        except (TypeError, ValueError, OverflowError):
            reasons.append("timestamps cannot be parsed")
    else:
        reasons.append("panel has no timestamps")

    first = last = None
    usable_days = 0.0
    gaps = 0
    if ts is not None and len(ts) >= 2:
        first, last = ts[0], ts[-1]
        usable_days = max(0.0, float((last - first).total_seconds() / 86400.0))
        if not ts.is_monotonic_increasing or ts.has_duplicates:
            reasons.append("timestamps are not strictly increasing")
        expected = pd.Timedelta(hours=1) if timeframe.upper() == "1H" else None
        if expected is not None and len(ts) >= 2:
            # Compare Timedeltas directly — DatetimeIndex.asi8 unit depends on
            # the source dtype (ns vs s) and must not be mixed with Timedelta.value.
            gaps = int(((ts[1:] - ts[:-1]) > (2 * expected)).sum())
            # Brief exchange holes are recorded on the report; they do not fail
            # coverage unless they exceed a day of 1H gap events.
            if gaps > MAX_ALLOWED_GAP_EVENTS:
                reasons.append(
                    f"panel contains {gaps} gaps over two bars (max {MAX_ALLOWED_GAP_EVENTS})"
                )
    sufficient = usable_days >= float(required_days)
    if not sufficient:
        reasons.append(f"usable horizon {usable_days:.1f}d < required {required_days}d")

    has_terminal_return = bool(rows and np.isfinite(returns[-1]).all())
    # Pipeline drops the incomplete last raw bar, so the saved last row has a
    # realized next-bar label (nonzero). A zero stub is also valid. Only NaN
    # terminal labels are a coverage failure.
    if rows and returns.size and not np.isfinite(returns[-1]).all():
        reasons.append("terminal return is non-finite")

    return PanelCoverage(
        timestamp_source=source,
        first_timestamp=first.isoformat() if first is not None else None,
        last_timestamp=last.isoformat() if last is not None else None,
        usable_days=usable_days,
        required_days=int(required_days),
        rows=rows,
        assets=assets,
        features=feature_count,
        valid_feature_rows=valid_feature_rows,
        has_terminal_return=has_terminal_return,
        gaps_over_two_bars=gaps,
        sufficient_horizon=sufficient,
        valid=not reasons,
        reasons=tuple(reasons),
    )
