"""Walk-forward time splits (no shuffle)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TimeSplit:
    train_end: int
    val_end: int
    test_end: int


def single_split(n: int, train_ratio: float = 0.8, val_ratio: float = 0.1) -> TimeSplit:
    """Simple chronological split: train | val | test."""
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    test_end = n
    # Adaptive floors for short smoke panels
    min_train = min(100, max(30, n // 2))
    min_val = min(50, max(10, n // 10))
    min_test = min(10, max(5, n // 20))
    train_end = max(train_end, min_train)
    val_end = max(val_end, train_end + min_val)
    val_end = min(val_end, max(train_end + 1, n - min_test))
    return TimeSplit(train_end=train_end, val_end=val_end, test_end=test_end)


def rolling_splits(
    n: int,
    train_size: int,
    val_size: int,
    step: int,
) -> list[TimeSplit]:
    splits: list[TimeSplit] = []
    start = 0
    while start + train_size + val_size < n:
        train_end = start + train_size
        val_end = train_end + val_size
        splits.append(TimeSplit(train_end=train_end, val_end=val_end, test_end=val_end))
        start += step
    return splits
