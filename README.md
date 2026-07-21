# OKX 多 Agent 横截面市场中性交易系统

Cross-sectional **market-neutral** multi-coin system on **OKX USDT perpetuals**, with a **multi-agent** stack:

- 规则策略 Agents（动量 / 均值回归 / **质量因子**；资金费率默认关闭）
- **LSTM-PPO RL Agent**（sb3-contrib `RecurrentPPO` + 截面注意力编码器）
- **MetaAgent** 自适应混合（多样性惩罚 + Regime 调节）
- **Risk / Execution / Monitor** 全链路（相关簇压缩、日亏熔断）

> ⚠️ 研究 / 模拟用途。**仅 Demo/Paper**，不保证盈利。非投资建议。

## 多 Agent 架构

```
                 ┌──────── MessageBus + MonitorAgent ────────┐
                 │                                           │
 DataAgent → FeatureAgent → ┌─ MomentumAgent ─┐              │
                            ├─ MeanRevAgent  ─┤→ MetaAgent → RiskAgent → ExecutionAgent
                            ├─ FundingAgent  ─┤     │
                            └─ RLAgent(LSTM) ─┘     │
                                                    ↓
                                          美元中性组合权重 (sum≈0)
```

| Agent | 职责 |
|-------|------|
| **DataAgent** | OKX 拉数 / 加载 panel |
| **FeatureAgent** | 技术指标 + 截面 zscore |
| **MomentumAgent** | 残差/多周期截面动量多空 |
| **MeanReversionAgent** | 短期反转 |
| **QualityFactorAgent** | 质量/低波/流动性/图残差复合因子 |
| **FundingAgent** | 资金费率 carry（**默认关闭**） |
| **RLAgent** | LSTM-PPO 策略（obs 维校验） |
| **MetaAgent** | prior × confidence × EWMA × 相关多样性 |
| **RegimeAgent** | 趋势/震荡/压力调节 prior |
| **RiskAgent** | gross/单币/日亏损/相关簇压缩/kill |
| **ExecutionAgent** | Demo 调仓 / dry-run（panel 符号对齐） |
| **MonitorAgent** | 事件总线日志 + summary |

- **动作**：N 维分数 → 去均值 + L1 归一 → 美元中性（`sum(w)≈0`，`sum(|w|)≈target_gross`）
- **RL 观测 Path A**：**单 bar 截面** `(N*F,)` + 持仓状态；时序由 **LSTM 隐状态**建模（非堆叠 seq_len 窗口）
- **标签**：`returns[t] = close[t+1]/close[t]-1`（next-bar）；特征仅用 ≤t 信息
- **Paper**：`paper_trade.py` / `run_system --mode paper` = **离线 panel 末 bar 回放**（非实时拉数）

## 快速开始

```bash
cd "/Users/jiangzhiwei/Documents/tl trading"

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"

# 1) 拉 OKX 永续 1H K 线（公开接口，无需密钥；可先缩短回看）
python scripts/collect_data.py --config configs/default.yaml --lookback-days 120

# 2) 构建横截面特征面板
python scripts/build_features.py --config configs/default.yaml

# 3) 训练（冒烟可用较小 timesteps）
python scripts/train.py --config configs/train_ppo.yaml --timesteps 50000

# 4) 回测（OOS）—— 无模型时默认跑 CS momentum baseline
python scripts/backtest.py --config configs/default.yaml --baseline
python scripts/backtest.py --config configs/default.yaml --model models/ppo_lstm_XXXX.zip

# 5) Paper dry-run（默认不下单）
python scripts/paper_trade.py --config configs/default.yaml --model models/ppo_lstm_XXXX.zip
# 真正打 Demo 单需要 .env 里 Demo API Key，并加 --confirm

# 6) ★ 完整多 Agent 系统
python scripts/run_system.py --mode health
python scripts/run_system.py --mode backtest --split test
python scripts/run_system.py --mode paper
python scripts/run_system.py --mode backtest --no-rl          # 仅规则 agents

# 7) 前端 Desk UI（算法可视化）
# 回测会写出 logs/dashboard/latest.json
cp logs/dashboard/latest.json tl-desk-ui/public/dashboard.json
cd tl-desk-ui && pnpm install && pnpm dev
# 浏览器打开 http://127.0.0.1:5173

# 8) ★ 全 AI 控盘（LSTM-PPO-CNN，关闭规则 agents）+ 特征过程可视化
python scripts/run_ai_control.py --config configs/train_ppo_cnn.yaml --timesteps 80000 --split test
# 输出：logs/ai_control/ai_control_summary.json
#       logs/ai_control/figures/feature_process.png
#       logs/ai_control/figures/feature_timeline.png
# 仅用已有模型重跑：
python scripts/run_ai_control.py --skip-train --model models/ppo_lstm_cnn_XXXX.zip
# 多 Agent 栈里「只开 RL」：
python scripts/run_system.py --mode backtest --agents-config configs/agents_ai_only.yaml --model models/ppo_lstm_cnn_XXXX.zip
```

## 配置

| 文件 | 说明 |
|------|------|
| `configs/default.yaml` | 全局：周期、费率、环境、paper 风控 |
| `configs/universe.yaml` | Top-N 币池（BTC/ETH/SOL/...） |
| `configs/train_ppo.yaml` | PPO/LSTM 超参 |
| `configs/train_ppo_cnn.yaml` | LSTM-PPO-CNN 训练（截面 CNN 编码器） |
| `configs/agents.yaml` | 多 Agent 开关、prior、风控 |
| `configs/agents_ai_only.yaml` | 全 AI：仅 RL + 风控/执行 |
| `.env.example` | OKX Demo 密钥模板 |

复制环境变量：

```bash
cp .env.example .env
# 填写 OKX Demo Trading API keys，OKX_DEMO=1
```

## 目录

```
src/tl_trading/
  agents/     # ★ 多 Agent：协议/信号/Meta/风控/执行/编排
  data/       # OKX 采集 + parquet
  features/   # 技术指标 + 截面归一
  envs/       # Gymnasium PortfolioEnv
  models/     # 可选 SharedCrossSectionalExtractor
  train/      # RecurrentPPO 训练
  backtest/   # 独立回测引擎 + 指标
  paper/      # Demo broker + 风控
scripts/      # CLI（含 run_system.py）
tests/
logs/agents/  # 多 Agent 事件 jsonl + summary
```

## 测试

```bash
pytest -q
```

## 设计要点

1. **多 Agent 分工**：信号并行 → Meta 混合 → Risk 闸门 → Execution
2. **美元中性强制投影**（所有路径共用 `project_market_neutral`）
3. **自适应 Meta**：prior × 信号置信度 × EWMA 归因表现
4. **时间切分**训练，禁止打乱跨时样本
5. Paper 默认 **dry-run**；`--confirm` 才发 Demo 单
6. 风控：gross / 单币 / 日亏损熔断 / kill switch

## 风险声明

- 加密货币衍生品高杠杆高风险
- 回测 ≠ 未来表现；成本/滑点/冲击可能被低估
- 请仅在 OKX **Demo** 环境验证逻辑

## License

MIT
