"""Feature-process visualization for LSTM-PPO-CNN full AI control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from loguru import logger


def _setup_cjk_font() -> None:
    """Prefer a system CJK font so Chinese labels render on macOS/Linux."""
    candidates = [
        "PingFang SC",
        "Heiti SC",
        "STHeiti",
        "Songti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "SimHei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return
    # path-based fallback (macOS)
    for path in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ):
        if Path(path).exists():
            try:
                font_manager.fontManager.addfont(path)
                prop = font_manager.FontProperties(fname=path)
                plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return
            except Exception:
                continue


_setup_cjk_font()

# Neutral categorical palette (dataviz defaults)
C_BLUE = "#2a78d6"
C_ORANGE = "#eb6834"
C_GREEN = "#1baf7a"
C_VIOLET = "#4a3aa7"
C_RED = "#e34948"
C_GRAY = "#6b6b6b"


def _short(sym: str) -> str:
    return (
        str(sym)
        .replace("-USDT-SWAP", "")
        .replace("/USDT:USDT", "")
        .replace("-USDT", "")
    )


def _pick_factor_idx(names: list[str], preferred: list[str], k: int = 12) -> list[int]:
    idx: list[int] = []
    for p in preferred:
        if p in names and names.index(p) not in idx:
            idx.append(names.index(p))
    for i, n in enumerate(names):
        if len(idx) >= k:
            break
        if i not in idx:
            idx.append(i)
    return idx[:k]


def render_feature_process_figure(
    *,
    panel: dict,
    t: int,
    weights: np.ndarray | None = None,
    attn: np.ndarray | None = None,
    stem_norm: np.ndarray | None = None,
    action_scores: np.ndarray | None = None,
    equity: np.ndarray | None = None,
    step_returns: np.ndarray | None = None,
    turnovers: np.ndarray | None = None,
    title: str = "LSTM-PPO-CNN 全 AI 控盘 · 特征过程",
    out_path: str | Path,
) -> Path:
    """6-panel figure: factors → CS → CNN stem → attention → AI weights → equity."""
    features = panel["features"]
    names = list(panel.get("feature_names") or [f"f{i}" for i in range(features.shape[2])])
    symbols = [_short(s) for s in panel["symbols"]]
    n = features.shape[1]
    t = int(np.clip(t, 0, features.shape[0] - 1))

    preferred = [
        "resid_mom_24",
        "mom_24",
        "mom_24_ex1",
        "rel_str_24",
        "ret_1",
        "neg_vol",
        "amihud",
        "trend_consistency",
        "pca_idio",
        "graph_resid",
        "beta_mkt",
        "vol_conf_mom",
    ]
    f_idx = _pick_factor_idx(names, preferred, k=min(12, len(names)))
    f_labels = [names[i] for i in f_idx]
    cs = features[t][:, f_idx].T  # (Fsel, N)

    fig = plt.figure(figsize=(14, 12), facecolor="white")
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    # 1) CS factor heatmap
    ax1 = fig.add_subplot(3, 2, 1)
    vmax = float(np.nanpercentile(np.abs(cs), 98)) or 1.0
    im1 = ax1.imshow(cs, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.set_yticks(range(len(f_labels)))
    ax1.set_yticklabels(f_labels, fontsize=7)
    ax1.set_xticks(range(n))
    ax1.set_xticklabels(symbols, rotation=45, ha="right", fontsize=8)
    ax1.set_title(f"① 截面因子 (CS z) @ t={t}", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # 2) Factor dispersion (box per factor)
    ax2 = fig.add_subplot(3, 2, 2)
    data_box = [features[t, :, i] for i in f_idx]
    bp = ax2.boxplot(data_box, vert=True, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(C_BLUE)
        patch.set_alpha(0.45)
    ax2.axhline(0, color=C_GRAY, lw=0.8, ls="--")
    ax2.set_xticklabels(f_labels, rotation=45, ha="right", fontsize=7)
    ax2.set_title("② 因子截面分布（中性化后）", fontsize=10)
    ax2.set_ylabel("z-score")

    # 3) CNN stem energy / raw feature energy proxy
    ax3 = fig.add_subplot(3, 2, 3)
    if stem_norm is not None and stem_norm.size:
        s = np.asarray(stem_norm).reshape(n, -1)
        energy = np.linalg.norm(s, axis=1)
        ax3.bar(range(n), energy, color=C_VIOLET, alpha=0.85)
        ax3.set_title("③ CNN stem 资产嵌入能量 ‖h‖", fontsize=10)
    else:
        energy = np.linalg.norm(features[t], axis=1)
        ax3.bar(range(n), energy, color=C_VIOLET, alpha=0.55)
        ax3.set_title("③ 资产特征能量 ‖x‖（无模型时）", fontsize=10)
    ax3.set_xticks(range(n))
    ax3.set_xticklabels(symbols, rotation=45, ha="right", fontsize=8)
    ax3.set_ylabel("L2")

    # 4) Attention over assets
    ax4 = fig.add_subplot(3, 2, 4)
    if attn is not None and np.asarray(attn).size:
        a = np.asarray(attn).reshape(-1)[:n]
        ax4.bar(range(n), a, color=C_ORANGE, alpha=0.9)
        ax4.set_title("④ CNN-Attention 资产权重", fontsize=10)
        ax4.set_ylabel("softmax α")
    else:
        ax4.text(0.5, 0.5, "无注意力缓存\n(需 CNN 模型前向)", ha="center", va="center")
        ax4.set_axis_off()
        ax4.set_title("④ CNN-Attention 资产权重", fontsize=10)
    ax4.set_xticks(range(n))
    ax4.set_xticklabels(symbols, rotation=45, ha="right", fontsize=8)

    # 5) AI action → market-neutral weights
    ax5 = fig.add_subplot(3, 2, 5)
    if weights is not None:
        w = np.asarray(weights, dtype=float).reshape(-1)[:n]
        colors = [C_GREEN if x >= 0 else C_RED for x in w]
        ax5.bar(range(n), w, color=colors, alpha=0.9)
        ax5.axhline(0, color=C_GRAY, lw=0.8)
        ax5.set_title("⑤ 全 AI 目标仓位 (美元中性)", fontsize=10)
        ax5.set_ylabel("weight")
        if action_scores is not None:
            sc = np.asarray(action_scores, dtype=float).reshape(-1)[:n]
            ax5_t = ax5.twinx()
            ax5_t.plot(range(n), sc, color=C_VIOLET, marker="o", lw=1.2, ms=4, alpha=0.7)
            ax5_t.set_ylabel("raw score", color=C_VIOLET)
    else:
        ax5.text(0.5, 0.5, "无仓位", ha="center", va="center")
        ax5.set_axis_off()
    ax5.set_xticks(range(n))
    ax5.set_xticklabels(symbols, rotation=45, ha="right", fontsize=8)

    # 6) Equity + turnover
    ax6 = fig.add_subplot(3, 2, 6)
    if equity is not None and len(equity) > 1:
        eq = np.asarray(equity, dtype=float)
        ax6.plot(eq, color=C_BLUE, lw=1.5, label="equity")
        ax6.set_title("⑥ 全 AI 控盘权益曲线", fontsize=10)
        ax6.set_ylabel("USDT")
        ax6.legend(loc="upper left", fontsize=8)
        if turnovers is not None and len(turnovers):
            ax6b = ax6.twinx()
            to = np.asarray(turnovers, dtype=float)
            ax6b.fill_between(np.arange(len(to)), to, color=C_ORANGE, alpha=0.25, label="turnover")
            ax6b.set_ylabel("L1 turnover", color=C_ORANGE)
        if step_returns is not None and len(step_returns):
            total = float(np.prod(1.0 + np.asarray(step_returns)) - 1.0)
            ax6.text(
                0.02,
                0.95,
                f"cum={total:.2%}",
                transform=ax6.transAxes,
                va="top",
                fontsize=9,
                color=C_GRAY,
            )
    else:
        ax6.text(0.5, 0.5, "无回测权益", ha="center", va="center")
        ax6.set_axis_off()

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Feature process figure → {}", out_path)
    return out_path


def render_feature_timeline(
    *,
    panel: dict,
    start: int,
    end: int,
    factor_name: str = "resid_mom_24",
    weights: np.ndarray | None = None,
    out_path: str | Path,
) -> Path:
    """Time × asset heatmap for one factor + optional weight overlay."""
    names = list(panel.get("feature_names") or [])
    idx = names.index(factor_name) if factor_name in names else 0
    fname = names[idx] if names else f"f{idx}"
    symbols = [_short(s) for s in panel["symbols"]]
    mat = panel["features"][start:end, :, idx].T  # (N, Tseg)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"特征时间过程 · {fname}", fontsize=13, fontweight="bold")
    ax = axes[0]
    vmax = float(np.nanpercentile(np.abs(mat), 98)) or 1.0
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(symbols)))
    ax.set_yticklabels(symbols, fontsize=8)
    ax.set_xlabel("bar index (OOS)")
    ax.set_title("截面因子随时间")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    ax2 = axes[1]
    if weights is not None and len(weights):
        w = np.asarray(weights)
        # net long/short book
        long_e = np.clip(w, 0, None).sum(axis=1)
        short_e = (-np.clip(w, None, 0)).sum(axis=1)
        ax2.fill_between(range(len(long_e)), long_e, color=C_GREEN, alpha=0.45, label="long gross")
        ax2.fill_between(range(len(short_e)), -short_e, color=C_RED, alpha=0.45, label="short gross")
        ax2.plot(w.sum(axis=1), color=C_VIOLET, lw=1.0, label="net")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.set_title("全 AI 仓位时间过程")
        ax2.set_xlabel("bar index (OOS)")
    else:
        ax2.set_axis_off()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def export_feature_process_json(
    *,
    panel: dict,
    t: int,
    metrics: dict[str, Any],
    weights: np.ndarray | None,
    attn: np.ndarray | None,
    figures: list[str],
    out_path: str | Path,
) -> Path:
    symbols = list(panel["symbols"])
    names = list(panel.get("feature_names") or [])
    t = int(np.clip(t, 0, panel["features"].shape[0] - 1))
    preferred = ["resid_mom_24", "mom_24", "ret_1", "neg_vol", "rel_str_24", "graph_resid"]
    f_idx = _pick_factor_idx(names, preferred, k=8)
    payload = {
        "title": "全 AI 控盘 · LSTM-PPO-CNN 特征过程",
        "t": t,
        "symbols": symbols,
        "feature_snapshot": {
            names[i]: panel["features"][t, :, i].astype(float).tolist() for i in f_idx
        },
        "weights": np.asarray(weights, dtype=float).tolist() if weights is not None else [],
        "attention": np.asarray(attn, dtype=float).reshape(-1).tolist() if attn is not None else [],
        "metrics": metrics,
        "figures": figures,
        "pipeline": [
            "OHLCV 对齐 → 多因子构造",
            "截面 z-score 中性化",
            "CNN stem 编码每个资产特征",
            "1D CNN 在资产轴上混合截面结构",
            "Attention 池化 → LSTM 时序状态",
            "PPO 策略头输出分数 → 美元中性投影",
            "成本感知平滑 / 风控后执行",
        ],
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
