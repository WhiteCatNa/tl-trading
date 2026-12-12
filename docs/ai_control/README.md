# 全 AI 控盘实验（LSTM-PPO-CNN）

探索性问题：若买卖完全交给 AI（关闭动量/均值回归/质量规则 agents），用 **截面 CNN + LSTM-PPO** 结果如何？特征过程如何可视化？

## 架构

```
OHLCV → 多因子 + CS z-score
      → CNN stem (per-asset MLP)
      → 1D CNN along asset axis (截面混合)
      → Attention pool
      → RecurrentPPO LSTM (时序)
      → 分数 → 美元中性投影
      → EMA 平滑 + min-L1 门控 → 回测
```

## 如何复现

```bash
python scripts/run_ai_control.py --config configs/train_ppo_cnn.yaml --timesteps 80000 --split test
python scripts/run_ai_control.py --skip-train --model models/ppo_lstm_cnn_XXXX.zip
```

## 探索性结果（OOS test，963 根 1H bar，~40 天）

| 模式 | total_return | sharpe | max_dd | avg_turnover |
|------|--------------|--------|--------|--------------|
| **Full AI LSTM-PPO-CNN**（30k steps 短训） | **−4.2%** | −3.52 | 5.8% | 0.135 |
| Rules multi-agent（momentum+quality，无 RL） | **+7.4%** | +4.96 | 2.7% | 0.056 |

解读（研究用途，非投资建议）：

1. **短训纯 RL 尚未学到可执行的截面结构**；换手约 2.4× 规则栈，成本吞噬收益。
2. 规则栈在同一 OOS 窗口仍保留文档所述「有 alpha、靠控换手赚钱」的特征。
3. 特征过程图见 `figures/feature_process.png`（CS 因子 → CNN stem → Attention → 仓位 → 权益）与 `figures/feature_timeline.png`。
4. 要严肃对比需 ≥3e5–1e6 timesteps + 与规则相同的成本约束奖励；本目录是**探索性脚手架**。

## 产物

- `ai_control_summary.json` — 指标对比
- `feature_process.json` — 末 bar 特征/注意力/仓位快照
- `figures/feature_process.png` — 六宫格特征过程
- `figures/feature_timeline.png` — 因子与仓位时间过程
