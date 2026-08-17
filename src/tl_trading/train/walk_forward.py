"""Walk-forward time splits (no shuffle)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TimeSplit:
    train_end: int
    val_end: int
    test_end: int


def single_split(n: int, train_ratio: float = 0.8, val_ratio: float = 0.1) -> TimeSplit:
    """Chronological split: train [0, train_end) | val [train_end, val_end) | test [val_end, n).

    Invariant always holds for n >= 0:
      0 <= train_end <= val_end <= test_end == n

    Short panels: floors shrink with n so train/val never exceed the series
    (old bug: min_train=30 on n=5 produced train_end=30 > test_end=5).
    """
    n = int(n)
    if n <= 0:
        return TimeSplit(train_end=0, val_end=0, test_end=0)
    if n == 1:
        return TimeSplit(train_end=1, val_end=1, test_end=1)

    tr = float(train_ratio)
    vr = float(val_ratio)
    if not (tr == tr) or tr <= 0:  # NaN / non-positive
        tr = 0.8
    if not (vr == vr) or vr < 0:
        vr = 0.1
    if tr + vr >= 0.99:
        # leave at least ~1% for test conceptually; clamp later by indices
        scale = 0.9 / (tr + vr)
        tr *= scale
        vr *= scale

    train_end = int(n * tr)
    val_end = int(n * (tr + vr))
    test_end = n

    # Floors scale with n — never larger than what can fit with ≥1 test bar when n≥3
    min_train = min(max(1, n // 2), max(1, n - 2))
    min_val = min(max(1, n // 10), max(1, (n - min_train) // 2 or 1))
    min_test = min(max(1, n // 20), max(1, n // 5))

    train_end = max(train_end, min_train)
    # Cap train so val+test can exist
    train_end = min(train_end, max(1, n - 2))

    val_end = max(val_end, train_end + min_val)
    # Leave room for test
    val_end = min(val_end, max(train_end, n - min_test))
    val_end = min(val_end, n)
    if val_end < train_end:
        val_end = train_end
    # Final hard invariant
    train_end = max(0, min(int(train_end), n))
    val_end = max(train_end, min(int(val_end), n))
    test_end = n
    return TimeSplit(train_end=train_end, val_end=val_end, test_end=test_end)


def rolling_splits(
    n: int,
    train_size: int,
    val_size: int,
    step: int,
) -> list[TimeSplit]:
    splits: list[TimeSplit] = []
    n = int(n)
    train_size = max(1, int(train_size))
    val_size = max(1, int(val_size))
    step = max(1, int(step))
    start = 0
    while start + train_size + val_size <= n:
        train_end = start + train_size
        val_end = train_end + val_size
        splits.append(TimeSplit(train_end=train_end, val_end=val_end, test_end=val_end))
        start += step
    return splits


def expanding_oos_windows(
    n: int,
    n_folds: int = 4,
    test_frac: float = 0.08,
    min_train: int = 800,
) -> list[TimeSplit]:
    """Non-overlapping expanding-style OOS windows (most recent last).

    ``test_frac`` is the aggregate OOS share. Each fold is a contiguous,
    non-overlapping test block of size approximately ``n*test_frac/n_folds``. Fields:
      train_end = test_start (bars before are the train prefix, unused by pure OOS roll)
      val_end   = test_start (no separate val)
      test_end  = exclusive end index of the OOS window

    Chronology: folds ordered oldest → newest. No shuffle.
    """
    n = int(n)
    n_folds = max(1, int(n_folds))
    min_train = max(0, int(min_train))
    if n < min_train + 20:
        return []
    tf = float(test_frac)
    if not (tf == tf) or tf <= 0:
        tf = 0.08
    tf = min(max(tf, 0.01), 0.5)
    test_size = max(int(n * tf / n_folds), 80)
    if test_size >= n:
        return []
    folds: list[TimeSplit] = []
    for i in range(n_folds):
        test_end = n - i * test_size
        test_start = test_end - test_size
        if test_start < int(min_train) or test_start < 0 or test_end <= test_start:
            break
        folds.append(TimeSplit(train_end=test_start, val_end=test_start, test_end=test_end))
    return list(reversed(folds))
