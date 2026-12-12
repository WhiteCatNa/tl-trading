#!/usr/bin/env python3
"""Full AI control experiment: LSTM-PPO-CNN only (no rule agents) + feature viz.

Compares:
  1) Pure RL (full AI) with optional risk gate
  2) Rule multi-agent baseline (momentum/quality, no RL) when requested
  3) Mixed multi-agent if an existing model is present

Outputs under logs/ai_control/:
  - feature process PNG (CS factors → CNN → attention → weights → equity)
  - timeline PNG
  - metrics JSON + dashboard-style summary
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tl_trading.agents.orchestrator import MultiAgentSystem, SystemConfig
from tl_trading.backtest.engine import run_backtest_weights
from tl_trading.backtest.metrics import compute_metrics
from tl_trading.config import load_config
from tl_trading.data.storage import load_panel
from tl_trading.models.feature_viz import (
    export_feature_process_json,
    render_feature_process_figure,
    render_feature_timeline,
)
from tl_trading.train.trainer import train_ppo
from tl_trading.train.walk_forward import single_split
from tl_trading.utils.logging import setup_logging
from tl_trading.utils.math import gate_rebalance, project_market_neutral, smooth_weights


def _resolve_panel(cfg) -> Path:
    p = Path(cfg.feature_dir) / f"panel_{cfg.timeframe}.parquet"
    if p.exists():
        return p
    # Optional fallback for git worktrees without local data
    main_checkout = os.environ.get("TL_MAIN_CHECKOUT")
    if main_checkout:
        alt = Path(main_checkout) / "data" / "features" / f"panel_{cfg.timeframe}.parquet"
        if alt.exists():
            return alt
    raise FileNotFoundError(f"Panel not found: {p}")


def _split_range(n: int, train_ratio: float, split: str) -> tuple[int, int]:
    sp = single_split(n, train_ratio=train_ratio, val_ratio=0.1)
    if split == "test":
        return sp.val_end, sp.test_end - 1
    if split == "val":
        return sp.train_end, sp.val_end - 1
    return max(32, 1), n - 1


def run_pure_rl_ai(
    model_path: Path,
    panel: dict,
    cfg,
    start: int,
    end: int,
    *,
    rebalance_alpha: float = 0.18,
    min_rebalance_l1: float = 0.12,
    apply_cost_controls: bool = True,
) -> dict:
    """Roll RecurrentPPO (CNN extractor) with same cost controls as live Meta."""
    from sb3_contrib import RecurrentPPO

    model = RecurrentPPO.load(str(model_path), device=cfg.train.device)
    features = panel["features"]
    returns = panel["returns"]
    funding = panel["funding"]
    n = features.shape[1]
    f = features.shape[2]
    obs_dim = n * f + n + 3

    weights_exec = np.zeros((end - start, n), dtype=np.float64)
    scores_hist = np.zeros((end - start, n), dtype=np.float64)
    attn_last = None
    stem_last = None

    lstm_states = None
    episode_start = np.ones((1,), dtype=bool)
    w = np.zeros(n, dtype=np.float64)
    equity = float(cfg.backtest.initial_equity)
    peak = equity

    # optional: grab features extractor for viz
    extractor = None
    try:
        extractor = model.policy.features_extractor
    except Exception:
        extractor = None

    for i, t in enumerate(range(start, end)):
        market = features[t].reshape(-1)
        net = float(np.sum(w))
        gross = float(np.sum(np.abs(w)))
        dd = 0.0 if peak <= 0 else (peak - equity) / peak
        port = np.concatenate([w, np.array([net, gross, dd])]).astype(np.float32)
        obs = np.clip(np.concatenate([market, port]).astype(np.float32), -10.0, 10.0)
        if obs.shape[0] != obs_dim:
            raise RuntimeError(f"obs dim mismatch: {obs.shape[0]} vs {obs_dim}")

        action, lstm_states = model.predict(
            obs,
            state=lstm_states,
            episode_start=episode_start,
            deterministic=True,
        )
        episode_start = np.zeros((1,), dtype=bool)
        action = np.asarray(action, dtype=np.float64).reshape(n)
        scores_hist[i] = action

        raw = project_market_neutral(action, target_gross=cfg.target_gross)
        if apply_cost_controls:
            new_w = smooth_weights(w, raw, alpha=rebalance_alpha, target_gross=cfg.target_gross)
            new_w = gate_rebalance(w, new_w, min_l1=min_rebalance_l1, target_gross=cfg.target_gross)
        else:
            new_w = raw

        weights_exec[i] = new_w
        turnover = float(np.sum(np.abs(new_w - w)))
        cost = turnover * ((cfg.backtest.fee_bps + cfg.backtest.slippage_bps) / 10_000.0)
        pnl = float(np.sum(new_w * returns[t]) - cost)
        if getattr(cfg.features, "use_funding", False) and getattr(cfg.env, "use_funding_pnl", False):
            pnl -= float(np.sum(new_w * funding[t]))
        equity *= 1.0 + pnl
        peak = max(peak, equity)
        w = new_w

        # refresh viz caches via a direct forward (does not change policy state)
        if extractor is not None and hasattr(extractor, "forward"):
            try:
                import torch

                with torch.no_grad():
                    ten = torch.as_tensor(obs, device=model.device).unsqueeze(0)
                    _ = extractor(ten)
                    if hasattr(extractor, "get_attention"):
                        a = extractor.get_attention()
                        if a is not None:
                            attn_last = a.squeeze().cpu().numpy()
                    if hasattr(extractor, "get_viz_bundle"):
                        bundle = extractor.get_viz_bundle()
                        if "stem" in bundle:
                            stem_last = bundle["stem"][0]
            except Exception:
                pass

    # re-simulate with shared engine for consistent metrics
    use_fund = getattr(cfg.features, "use_funding", False) and getattr(cfg.env, "use_funding_pnl", False)
    sim = run_backtest_weights(
        weights=weights_exec,
        returns=returns[start:end],
        funding=funding[start:end] if use_fund else np.zeros_like(returns[start:end]),
        fee_bps=cfg.backtest.fee_bps,
        slippage_bps=cfg.backtest.slippage_bps,
        initial_equity=cfg.backtest.initial_equity,
        target_gross=cfg.target_gross,
        project=False,
    )
    metrics = compute_metrics(
        equity=sim["equity"],
        step_returns=sim["step_returns"],
        turnovers=sim["turnovers"],
        nets=sim["nets"],
        grosses=sim["grosses"],
        timeframe=cfg.timeframe,
    )
    metrics.update(
        {
            "mode": "full_ai_lstm_ppo_cnn",
            "start": int(start),
            "end": int(end),
            "model": str(model_path),
            "cost_controls": bool(apply_cost_controls),
            "rebalance_alpha": float(rebalance_alpha),
            "min_rebalance_l1": float(min_rebalance_l1),
        }
    )
    return {
        "metrics": metrics,
        **sim,
        "scores": scores_hist,
        "attn_last": attn_last,
        "stem_last": stem_last,
        "last_weights": weights_exec[-1] if len(weights_exec) else np.zeros(n),
        "last_scores": scores_hist[-1] if len(scores_hist) else np.zeros(n),
    }


def run_rules_baseline(cfg, agents_cfg: dict, split: str) -> dict:
    sys_raw = agents_cfg.get("system", {})
    risk_raw = agents_cfg.get("risk", {}) or {}
    system = SystemConfig(
        enable_momentum=True,
        enable_mean_reversion=bool(sys_raw.get("enable_mean_reversion", True)),
        enable_funding=False,
        enable_quality=True,
        enable_rl=False,
        enable_regime=True,
        adaptive_meta=True,
        agent_prior={"momentum": 0.55, "mean_reversion": 0.05, "quality": 0.40, "rl": 0.0},
        rebalance_alpha=float(sys_raw.get("rebalance_alpha", 0.18)),
        min_rebalance_l1=float(sys_raw.get("min_rebalance_l1", 0.12)),
        corr_penalty=float(sys_raw.get("corr_penalty", 0.65)),
        meta_shrink=float(sys_raw.get("meta_shrink", 0.05)),
    )
    mas = MultiAgentSystem(cfg, system=system, dry_run=True, risk_cfg=risk_raw)
    return mas.run_backtest(split=split)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full AI control with LSTM-PPO-CNN + feature viz")
    parser.add_argument("--config", default="configs/train_ppo_cnn.yaml")
    parser.add_argument("--agents-config", default="configs/agents.yaml")
    parser.add_argument("--panel", default=None)
    parser.add_argument("--model", default=None, help="Existing model zip; skip train if set")
    parser.add_argument("--timesteps", type=int, default=None, help="Override train timesteps")
    parser.add_argument("--split", choices=["test", "val", "all"], default="test")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--compare-rules", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-cost-controls", action="store_true", help="Raw AI weights every bar")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    # Prefer train_ppo_cnn.yaml; fall back to train_ppo.yaml
    cfg_path = args.config
    if not (ROOT / cfg_path).exists() and cfg_path == "configs/train_ppo_cnn.yaml":
        cfg_path = "configs/train_ppo.yaml"

    cfg = load_config(cfg_path)
    setup_logging(log_dir=cfg.log_dir)

    panel_path = Path(args.panel) if args.panel else _resolve_panel(cfg)
    # ensure trainer/env use same panel dir
    if not Path(cfg.feature_dir).exists():
        cfg.feature_dir = str(panel_path.parent)
        cfg.data_dir = str(Path(panel_path).parents[1]) if panel_path.parent.name == "features" else cfg.data_dir

    panel = load_panel(panel_path)
    n = panel["features"].shape[0]
    start, end = _split_range(n, cfg.train.train_ratio, args.split)
    print(f"Panel {panel['features'].shape} | split={args.split} bars [{start}, {end})")

    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg.log_dir) / "ai_control"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- train CNN-LSTM-PPO if needed ---
    model_path: Path | None = Path(args.model) if args.model else None
    if model_path is None and not args.skip_train:
        steps = args.timesteps
        if steps is None:
            # exploratory default: enough to see structure without multi-hour wait
            steps = int(getattr(cfg.train, "total_timesteps", 80_000))
            steps = min(steps, 80_000)
        print(f"Training LSTM-PPO-CNN for {steps} timesteps ...")
        model_path = train_ppo(
            cfg,
            panel_path=panel_path,
            total_timesteps=steps,
            use_custom_extractor=True,
            extractor="cnn",
            model_prefix="ppo_lstm_cnn",
        )
        print(f"Model: {model_path}")
    elif model_path is None:
        # latest cnn or any ppo
        md = Path(cfg.model_dir)
        cands = sorted(md.glob("ppo_lstm_cnn_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            cands = sorted(md.glob("ppo_lstm_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            main_checkout = os.environ.get("TL_MAIN_CHECKOUT")
            if main_checkout:
                alt = Path(main_checkout) / "models"
                cands = sorted(alt.glob("ppo_lstm_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise FileNotFoundError("No model found; run without --skip-train")
        model_path = cands[0]
        print(f"Using existing model: {model_path}")

    # --- full AI control ---
    agents_raw = {}
    ap = ROOT / args.agents_config
    if ap.exists():
        agents_raw = yaml.safe_load(ap.read_text(encoding="utf-8")) or {}
    sys_raw = agents_raw.get("system", {})
    alpha = float(sys_raw.get("rebalance_alpha", getattr(cfg.env, "rebalance_alpha", 0.18)))
    min_l1 = float(sys_raw.get("min_rebalance_l1", getattr(cfg.env, "min_rebalance_l1", 0.12)))

    ai = run_pure_rl_ai(
        model_path,
        panel,
        cfg,
        start,
        end,
        rebalance_alpha=alpha,
        min_rebalance_l1=min_l1,
        apply_cost_controls=not args.no_cost_controls,
    )
    print("=== Full AI (LSTM-PPO-CNN) ===")
    print(json.dumps(ai["metrics"], indent=2, default=str))

    # --- optional rules baseline ---
    rules_metrics = None
    if args.compare_rules:
        try:
            rules = run_rules_baseline(cfg, agents_raw, split=args.split)
            rules_metrics = rules["metrics"]
            print("=== Rules multi-agent (no RL) ===")
            print(json.dumps(rules_metrics, indent=2, default=str))
        except Exception as e:
            print(f"[warn] rules baseline failed: {e}")

    # --- feature process visualization ---
    t_snap = min(end - 1, panel["features"].shape[0] - 1)
    fig1 = fig_dir / "feature_process.png"
    render_feature_process_figure(
        panel=panel,
        t=t_snap,
        weights=ai["last_weights"],
        attn=ai.get("attn_last"),
        stem_norm=ai.get("stem_last"),
        action_scores=ai.get("last_scores"),
        equity=ai["equity"],
        step_returns=ai["step_returns"],
        turnovers=ai["turnovers"],
        title="LSTM-PPO-CNN 全 AI 控盘 · 特征过程可视化",
        out_path=fig1,
    )
    fig2 = fig_dir / "feature_timeline.png"
    render_feature_timeline(
        panel=panel,
        start=start,
        end=end,
        factor_name="resid_mom_24",
        weights=ai["weights"],
        out_path=fig2,
    )

    summary = {
        "full_ai": ai["metrics"],
        "rules_baseline": rules_metrics,
        "figures": [str(fig1), str(fig2)],
        "model": str(model_path),
        "panel": str(panel_path),
        "split": args.split,
        "note": "Research / paper only. Not investment advice.",
    }
    # relative comparison
    if rules_metrics and "total_return" in ai["metrics"] and "total_return" in rules_metrics:
        summary["delta_total_return_ai_minus_rules"] = float(
            ai["metrics"]["total_return"] - rules_metrics["total_return"]
        )
        summary["delta_sharpe_ai_minus_rules"] = float(
            ai["metrics"].get("sharpe", 0) - rules_metrics.get("sharpe", 0)
        )

    summary_path = out_dir / "ai_control_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    export_feature_process_json(
        panel=panel,
        t=t_snap,
        metrics=ai["metrics"],
        weights=ai["last_weights"],
        attn=ai.get("attn_last"),
        figures=[str(fig1), str(fig2)],
        out_path=out_dir / "feature_process.json",
    )

    # also dump equity for quick plots
    np.savetxt(out_dir / "ai_equity.csv", ai["equity"], delimiter=",")

    print(f"summary: {summary_path}")
    print(f"figures: {fig1}")
    print(f"figures: {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
