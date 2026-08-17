"""Audit data capability metadata and fail-closed evidence checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def inspect_data_capabilities(data_dir: str | Path = "data") -> dict[str, Any]:
    root = Path(data_dir)
    files = [p for p in root.rglob("*") if p.is_file()] if root.exists() else []
    names = [p.name.lower() for p in files]
    options = any(any(token in name for token in ("option", "iv", "greek", "expiry")) for name in names)
    return {
        "data_dir": str(root),
        "file_count": len(files),
        "options_data_available": options,
        "raw_market_data_available": any("raw" in str(p.parent).lower() for p in files),
        "evidence": "filesystem scan only; no synthetic data counted as historical",
    }
