"""Parquet storage helpers for OHLCV and feature panels."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_path(raw_dir: str | Path, okx_id: str, timeframe: str) -> Path:
    safe = okx_id.replace("/", "_")
    return Path(raw_dir) / f"{safe}_{timeframe}.parquet"


def save_ohlcv(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    out = df.copy()
    if "ts" in out.columns:
        out["ts"] = pd.to_datetime(out["ts"], utc=True)
        out = out.sort_values("ts").drop_duplicates("ts")
    out.to_parquet(path, index=False)
    return path


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
    return df


def save_panel(path: str | Path, panel: dict) -> Path:
    """Save feature panel dict with numpy arrays via npz sidecar + meta parquet."""
    import numpy as np

    path = Path(path)
    ensure_dir(path.parent)
    # drop non-array metadata keys
    skip = {"factor_groups"}
    np.savez_compressed(
        path.with_suffix(".npz"),
        features=panel["features"],
        returns=panel["returns"],
        funding=panel.get("funding", np.zeros_like(panel["returns"])),
        timestamps=np.asarray(panel["timestamps"], dtype="datetime64[ns]"),
        symbols=np.asarray(panel["symbols"]),
        feature_names=np.asarray(panel["feature_names"]),
    )
    meta = pd.DataFrame(
        {
            "n_timestamps": [panel["features"].shape[0]],
            "n_symbols": [panel["features"].shape[1]],
            "n_features": [panel["features"].shape[2]],
            "symbols": [",".join(panel["symbols"])],
            "feature_names": [",".join(panel["feature_names"])],
        }
    )
    meta.to_parquet(path, index=False)
    return path


def load_panel(path: str | Path) -> dict:
    import numpy as np

    path = Path(path)
    npz_path = path.with_suffix(".npz")
    if not npz_path.exists():
        # allow loading directly from .npz
        if path.suffix == ".npz" and path.exists():
            npz_path = path
        else:
            raise FileNotFoundError(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    return {
        "features": data["features"],
        "returns": data["returns"],
        "funding": data["funding"],
        "timestamps": data["timestamps"],
        "symbols": data["symbols"].tolist(),
        "feature_names": data["feature_names"].tolist(),
    }
