# TL Trading — OKX Multi-Agent Market-Neutral System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-RecurrentPPO-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Exchange](https://img.shields.io/badge/Exchange-OKX%20USDT%20Perp%20(Demo)-111111?style=flat-square)](https://www.okx.com/)
[![Desk UI](https://img.shields.io/badge/Desk%20UI-React%20%2B%20Vite%20%2B%20Tailwind-38bdf8?style=flat-square)](./tl-desk-ui)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f?style=flat-square)](./LICENSE)

面向 **OKX USDT 永续合约** 的**横截面市场中性（Dollar-Neutral）多 Agent 量化研究与模拟交易系统**，包含规则策略栈、可选的 **LSTM-PPO / CNN 强化学习智能体**、自适应 Meta 混合层、独立风控与回测审计模块，以及配套的 **React + FastAPI 可视化交易台（Desk UI）**。

> ⚠️ **免责声明**：本项目仅供量化算法研究、因果特征工程与 **OKX Demo / Paper 模拟环境** 教学演示，不构成任何投资建议，也不保证任何盈利。加密货币衍生品杠杆风险极高，默认关闭实盘且所有下单路径默认 `dry-run`。

---

## 核心架构

```text
                 ┌──────── MessageBus + MonitorAgent ────────┐
                 │                                           │
 DataAgent → FeatureAgent → ┌─ MomentumAgent    ─┐           │
                            ├─ MeanRevAgent     ─┤→ MetaAgent → RiskAgent → ExecutionAgent
                            ├─ QualityAgent     ─┤     │           │
                            ├─ FundingAgent     ─┤     │     RegimeAgent / PositionBudget
                            └─ RLAgent (LSTM)   ─┘     │
                                                       ↓
                                            美元中性目标权重 (sum(w) ≈ 0)
```

| Agent | 核心职责 |
|---|---|
| **DataAgent** | 拉取 OKX 永续合约 OHLCV / 加载本地 Parquet 面板 |
| **FeatureAgent** | 计算技术指标、跨资产特征与截面 Z-Score（严格因果，仅使用 `≤ t` 信息） |
| **MomentumAgent** | 残差/多周期横截面动量多空信号（当前默认主力信号） |
| **MeanReversionAgent** | 短期横截面反转信号 |
| **QualityFactorAgent** | 低波 / 流动性 / 图残差复合质量因子 |
| **FundingAgent** | 资金费率 Carry 信号（默认关闭） |
| **RLAgent** | `sb3-contrib` `RecurrentPPO`（单 bar 截面 + LSTM 隐状态，支持 CNN 截面编码器，带观测维度校验） |
| **MetaAgent** | `prior × confidence × EWMA × 相关性多样性` 自适应混合，叠加 EMA 平滑与最小 L1 换手门控 |
| **RegimeAgent** | 根据市场趋势 / 震荡 / 压力状态调节策略先验 |
| **RiskAgent** | 总杠杆 / 单币上限 / 日亏熔断 / 相关簇压缩 / Kill Switch |
| **ExecutionAgent** | 离线回测或 OKX Demo 模拟调仓（默认 `dry-run`，显式 `--confirm` 才提交模拟单） |
| **MonitorAgent** | 事件总线结构化日志（JSONL）与运行摘要 |

### 关键工程不变量

- **严格因果标签**：`returns[t] = close[t+1] / close[t] - 1`，所有特征仅使用 `≤ t` 时刻信息，禁止 `bfill` 或未来全样本统计量泄漏。
- **强制美元中性投影**：所有信号与执行路径共用 `project_market_neutral`，保证 `sum(w) ≈ 0`、`sum(|w|) ≈ target_gross`。
- **换手与成本感知**：1H 级别默认开启 EMA 权重平滑（`rebalance_alpha`）与最小调仓门槛（`min_rebalance_l1`），避免高频换手吞噬 Alpha。
- **Demo 优先与防误操作**：强制默认 `OKX_DEMO=1` 与 `dry-run`；无网络 I/O 离线回测保障结果可复现。

---

## 特征过程与全 AI 控盘实验可视化

仓库内置探索性实验 `scripts/run_ai_control.py`（详见 [docs/ai_control/README.md](docs/ai_control/README.md)），用于对比纯 **LSTM-PPO-CNN** 强化学习控盘与规则多 Agent 组合，并可视化从横截面因子、CNN/Attention 隐层到目标仓位与权益曲线的完整决策过程：

<p align="center">
  <img src="docs/ai_control/figures/feature_process.png" alt="Cross-sectional feature process visualization" width="100%" />
</p>

<p align="center">
  <img src="docs/ai_control/figures/feature_timeline.png" alt="Feature and portfolio timeline" width="100%" />
</p>

---

## 快速开始

```bash
git clone https://github.com/WhiteCatNa/tl-trading.git
cd tl-trading

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
```

### 1. 准备数据与特征面板（公开接口，无需 API Key）

```bash
# 拉取 OKX 永续 1H K 线
python scripts/collect_data.py --config configs/default.yaml --lookback-days 120

# 构建横截面特征面板
python scripts/build_features.py --config configs/default.yaml
```

### 2. 运行多 Agent 回测与单元测试

```bash
# 运行测试套件
pytest -q

# 健康检查 & 完整多 Agent 样本外回测（仅规则栈）
python scripts/run_system.py --mode health
python scripts/run_system.py --mode backtest --split test --no-rl

# 可选：训练 RecurrentPPO 模型并回测
python scripts/train.py --config configs/train_ppo.yaml --timesteps 50000
python scripts/backtest.py --config configs/default.yaml --model models/ppo_lstm_XXXX.zip
```

### 3. 启动可视化交易台（Desk UI）

```bash
# 导出回测仪表盘数据
cp logs/dashboard/latest.json tl-desk-ui/public/dashboard.json

# 后端 Desk API（127.0.0.1:8787）
python scripts/desk_api.py

# 前端界面（http://127.0.0.1:5173）
cd tl-desk-ui && pnpm install && pnpm dev
```

### 4. OKX Demo 模拟盘（可选）

```bash
cp .env.example .env
# 在 .env 中填写 OKX Demo Trading API Keys，保持 OKX_DEMO=1

# 默认 dry-run（不实际发单）
python scripts/run_demo_live.py --once

# 仅在确认 Demo 环境后添加 --confirm 发送模拟单
python scripts/run_demo_live.py --once --confirm
```

---

## 配置与目录结构

| 路径 | 说明 |
|---|---|
| `configs/default.yaml` | 全局配置：周期、费率/滑点、环境与 Paper 风控参数 |
| `configs/universe.yaml` | 永续合约币池（BTC / ETH / SOL 等） |
| `configs/agents.yaml` | 多 Agent 开关、先验权重与调仓成本控制参数 |
| `configs/train_ppo.yaml` / `train_ppo_cnn.yaml` | RecurrentPPO / CNN 策略训练超参数 |
| `.env.example` | OKX Demo 密钥环境变量模板 |

```text
tl-trading/
├── src/tl_trading/
│   ├── agents/       # 多 Agent 核心（信号 / Meta / Regime / Risk / Execution / Monitor）
│   ├── data/         # OKX 行情采集与 Parquet 存储
│   ├── features/     # 技术指标、跨资产与横截面标准化流水线
│   ├── envs/         # Gymnasium PortfolioEnv 与成本感知奖励
│   ├── models/       # SharedCrossSectionalExtractor / CNN 编码器与特征可视化
│   ├── train/        # RecurrentPPO 训练与严格时间切分（Walk-Forward）
│   ├── backtest/     # 离线回测引擎、绩效指标与归因
│   ├── paper/        # OKX Demo Broker、持仓预算与风控闸门
│   ├── research/     # 因子研究、审计、压力测试与发布检查
│   └── dashboard/    # Desk UI 数据导出
├── scripts/          # 采集、特征、训练、回测、全 AI 实验与 Desk API 入口
├── tl-desk-ui/       # React + Vite + Tailwind + Lightweight Charts 可视化前端
├── docs/             # 因子说明、AI 控盘实验报告与性能文档
└── tests/            # 单元测试与不变量回归测试
```

---

## 许可协议

本项目采用 [MIT License](./LICENSE) 开源。
