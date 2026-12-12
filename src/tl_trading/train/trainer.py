"""RecurrentPPO training orchestration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from tl_trading.config import AppConfig
from tl_trading.data.storage import load_panel
from tl_trading.envs.portfolio_env import PortfolioEnv
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.seed import set_seed


def _resolve_factor_idx(panel: dict, name: str) -> int | None:
    names = panel.get("feature_names") or []
    if name in names:
        return int(names.index(name))
    for cand in ("resid_mom_24", "mom_24", "mom_24_ex1", "rel_str_24"):
        if cand in names:
            return int(names.index(cand))
    return None


def _make_env_fn(
    features: np.ndarray,
    returns: np.ndarray,
    funding: np.ndarray,
    cfg: AppConfig,
    start_idx: int | None,
    end_idx: int,
    seed: int,
    factor_idx: int | None = None,
):
    def _fn() -> PortfolioEnv:
        return PortfolioEnv(
            features=features,
            returns=returns,
            funding=funding,
            seq_len=cfg.seq_len,
            target_gross=cfg.target_gross,
            fee_bps=cfg.fee_bps,
            slippage_bps=cfg.slippage_bps,
            episode_len=cfg.episode_len,
            initial_equity=cfg.env.initial_equity,
            turnover_coef=cfg.env.reward_turnover_coef,
            dd_coef=cfg.env.reward_dd_coef,
            sharpe_coef=getattr(cfg.env, "reward_sharpe_coef", 0.15),
            vol_pen_coef=getattr(cfg.env, "reward_vol_pen_coef", 0.08),
            factor_align_coef=getattr(cfg.env, "reward_factor_align_coef", 0.02),
            factor_idx=factor_idx,
            use_funding_pnl=getattr(cfg.env, "use_funding_pnl", False)
            and getattr(cfg.features, "use_funding", False),
            rebalance_alpha=float(getattr(cfg.env, "rebalance_alpha", 0.18)),
            min_rebalance_l1=float(getattr(cfg.env, "min_rebalance_l1", 0.20)),
            random_start=cfg.env.random_start,
            start_idx=start_idx,
            end_idx=end_idx,
            seed=seed,
        )

    return _fn


def build_vec_env(
    panel: dict,
    cfg: AppConfig,
    end_idx: int,
    n_envs: int = 1,
    seed: int = 42,
) -> DummyVecEnv:
    features = panel["features"]
    returns = panel["returns"]
    funding = panel["funding"]
    factor_idx = _resolve_factor_idx(panel, getattr(cfg.env, "factor_align_name", "resid_mom_24"))
    fns = [
        _make_env_fn(features, returns, funding, cfg, None, end_idx, seed + i, factor_idx=factor_idx)
        for i in range(n_envs)
    ]
    return DummyVecEnv(fns)


def train_ppo(
    cfg: AppConfig,
    panel_path: str | Path | None = None,
    total_timesteps: int | None = None,
    use_custom_extractor: bool = False,
    extractor: str = "attn",
    model_prefix: str | None = None,
) -> Path:
    from sb3_contrib import RecurrentPPO

    set_seed(cfg.train.seed)
    path = Path(panel_path) if panel_path else Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet"
    panel = load_panel(path)
    n = panel["features"].shape[0]
    split = single_split(n, train_ratio=cfg.train.train_ratio, val_ratio=0.1)
    logger.info(
        "Panel T={} N={} F={} | train_end={} val_end={} test_end={}",
        n,
        panel["features"].shape[1],
        panel["features"].shape[2],
        split.train_end,
        split.val_end,
        split.test_end,
    )

    # train only on train segment
    train_panel = {
        "features": panel["features"][: split.train_end],
        "returns": panel["returns"][: split.train_end],
        "funding": panel["funding"][: split.train_end],
        "symbols": panel["symbols"],
        "feature_names": panel["feature_names"],
        "timestamps": panel["timestamps"][: split.train_end],
    }
    env = build_vec_env(
        train_panel,
        cfg,
        end_idx=len(train_panel["features"]) - 1,
        n_envs=cfg.train.n_envs,
        seed=cfg.train.seed,
    )

    policy_kwargs: dict[str, Any] = dict(
        lstm_hidden_size=cfg.train.lstm_hidden_size,
        n_lstm_layers=cfg.train.n_lstm_layers,
        enable_critic_lstm=cfg.train.enable_critic_lstm,
        net_arch=dict(pi=list(cfg.train.net_arch_pi), vf=list(cfg.train.net_arch_vf)),
    )
    extractor_kind = (extractor or "attn").lower()
    if use_custom_extractor:
        from tl_trading.models.policies import build_features_extractor_kwargs

        n_assets = panel["features"].shape[1]
        n_features = panel["features"].shape[2]
        cls, kwargs = build_features_extractor_kwargs(
            extractor_kind,
            n_assets=n_assets,
            n_features=n_features,
            hidden=int(getattr(cfg.train, "extractor_hidden", 64) or 64),
            attn_hidden=32,
            cnn_channels=int(getattr(cfg.train, "cnn_channels", 64) or 64),
        )
        policy_kwargs.update(
            features_extractor_class=cls,
            features_extractor_kwargs=kwargs,
        )
        logger.info("Features extractor: {} kwargs={}", cls.__name__, kwargs)

    device = cfg.train.device
    model = RecurrentPPO(
        "MlpLstmPolicy",
        env,
        n_steps=cfg.train.n_steps,
        batch_size=cfg.train.batch_size,
        n_epochs=cfg.train.n_epochs,
        gamma=cfg.train.gamma,
        gae_lambda=getattr(cfg.train, "gae_lambda", 0.95),
        clip_range=getattr(cfg.train, "clip_range", 0.2),
        learning_rate=cfg.train.learning_rate,
        ent_coef=cfg.train.ent_coef,
        vf_coef=getattr(cfg.train, "vf_coef", 0.5),
        max_grad_norm=getattr(cfg.train, "max_grad_norm", 0.5),
        policy_kwargs=policy_kwargs,
        verbose=1,
        seed=cfg.train.seed,
        device=device,
        tensorboard_log=str(Path(cfg.log_dir) / "tb"),
    )

    Path(cfg.model_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    prefix = model_prefix or ("ppo_lstm_cnn" if extractor_kind in ("cnn", "cnn_cs", "lstm_ppo_cnn") else "ppo_lstm")
    ckpt_dir = Path(cfg.model_dir) / f"ckpt_{ts}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = CheckpointCallback(
        save_freq=max(cfg.train.checkpoint_freq // max(cfg.train.n_envs, 1), 1),
        save_path=str(ckpt_dir),
        name_prefix=prefix,
    )

    steps = int(total_timesteps or cfg.train.total_timesteps)
    logger.info(
        "Training RecurrentPPO ({}) for {} timesteps on device={} ...",
        prefix,
        steps,
        device,
    )
    model.learn(total_timesteps=steps, callback=checkpoint_cb, progress_bar=False)

    out = Path(cfg.model_dir) / f"{prefix}_{ts}.zip"
    model.save(str(out))
    meta_path = Path(cfg.model_dir) / f"{prefix}_{ts}_meta.npz"
    np.savez(
        meta_path,
        train_end=split.train_end,
        val_end=split.val_end,
        test_end=split.test_end,
        symbols=np.asarray(panel["symbols"]),
        extractor=np.asarray(extractor_kind),
        n_features=panel["features"].shape[2],
        n_assets=panel["features"].shape[1],
    )
    logger.info("Saved model → {}", out)
    env.close()
    return out
