"""Configuration loading with YAML + environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]


class SymbolSpec(BaseModel):
    okx_id: str
    ccxt_symbol: str


class FeaturesConfig(BaseModel):
    ret_windows: list[int] = Field(default_factory=lambda: [1, 6, 24, 72, 168])
    vol_window: int = 24
    rsi_window: int = 14
    use_funding: bool = False  # disabled by default — noisy for CS books
    cs_method: str = "zscore"


class EnvConfig(BaseModel):
    reward_turnover_coef: float = 0.05
    reward_dd_coef: float = 0.35
    reward_sharpe_coef: float = 0.15
    reward_vol_pen_coef: float = 0.08
    reward_factor_align_coef: float = 0.02
    factor_align_name: str = "ir_mom_24"
    use_funding_pnl: bool = False
    # Cost-aware rebalance under fee 5 + slip 2 bps (goal scan optimal)
    rebalance_alpha: float = 0.18
    min_rebalance_l1: float = 0.20
    initial_equity: float = 10_000.0
    random_start: bool = True
    risk_free_rate: float = 0.03
    trading_days_per_year: int = 252


class TrainConfig(BaseModel):
    seed: int = 42
    total_timesteps: int = 200_000
    n_envs: int = 4
    train_ratio: float = 0.8
    n_steps: int = 1024
    batch_size: int = 128
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    learning_rate: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lstm_hidden_size: int = 128
    n_lstm_layers: int = 1
    enable_critic_lstm: bool = True
    net_arch_pi: list[int] = Field(default_factory=lambda: [128, 64])
    net_arch_vf: list[int] = Field(default_factory=lambda: [128, 64])
    device: str = "auto"
    checkpoint_freq: int = 50_000
    eval_freq: int = 25_000
    tb_log: str = "logs/tb"


class BacktestConfig(BaseModel):
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    initial_equity: float = 10_000.0


class PaperConfig(BaseModel):
    poll_seconds: int = 86400  # default live/paper rebalance every 24h
    max_gross: float = 1.0
    max_weight: float = 0.25
    max_daily_loss_pct: float = 3.0
    order_type: str = "market"
    dry_run: bool = True
    min_notional_usdt: float = 10.0  # floor non-zero legs to this USDT notional
    min_rebalance_l1: float = 0.20  # hold if L1 vs exchange book below this


class AppConfig(BaseModel):
    universe_file: str = "configs/universe.yaml"
    timeframe: str = "1H"
    lookback_days: int = 1095
    seq_len: int = 32
    target_gross: float = 1.0
    fee_bps: float = 5.0
    slippage_bps: float = 2.0
    episode_len: int = 720
    data_dir: str = "data"
    raw_dir: str = "data/raw"
    feature_dir: str = "data/features"
    model_dir: str = "models"
    log_dir: str = "logs"
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    symbols: list[SymbolSpec] = Field(default_factory=list)

    @property
    def n_assets(self) -> int:
        return len(self.symbols)

    def path(self, *parts: str) -> Path:
        p = ROOT.joinpath(*parts) if not Path(parts[0]).is_absolute() else Path(parts[0])
        return p


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k == "defaults":
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "defaults" in data:
        parent = _load_yaml(_resolve_path(data["defaults"]))
        data = _deep_merge(parent, data)
    return data


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def load_universe(path: str | Path) -> list[SymbolSpec]:
    raw = _load_yaml(_resolve_path(path))
    return [SymbolSpec(**s) for s in raw.get("symbols", [])]


def load_config(config_path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load app config from YAML, merge universe symbols, apply env overrides."""
    load_dotenv(ROOT / ".env", override=False)
    data = _load_yaml(_resolve_path(config_path))
    cfg = AppConfig.model_validate(data)

    universe_path = data.get("universe_file", cfg.universe_file)
    cfg.symbols = load_universe(universe_path)

    # Env overrides
    if os.getenv("TL_DATA_DIR"):
        cfg.data_dir = os.environ["TL_DATA_DIR"]
        cfg.raw_dir = str(Path(cfg.data_dir) / "raw")
        cfg.feature_dir = str(Path(cfg.data_dir) / "features")
    if os.getenv("TL_MODEL_DIR"):
        cfg.model_dir = os.environ["TL_MODEL_DIR"]
    if os.getenv("TL_LOG_DIR"):
        cfg.log_dir = os.environ["TL_LOG_DIR"]

    return cfg


def okx_credentials() -> dict[str, str]:
    load_dotenv(ROOT / ".env", override=False)
    return {
        "apiKey": os.getenv("OKX_API_KEY", ""),
        "secret": os.getenv("OKX_API_SECRET", ""),
        "password": os.getenv("OKX_API_PASSPHRASE", ""),
        "demo": os.getenv("OKX_DEMO", "1"),
    }
