# TL Trading — Agent 工作约束

> 资深量化系统工程师视角。逻辑正确性优先于重构；先核对数据流与因果标签，再改代码。
> 研究/Demo 用途。**仅 OKX 模拟盘**。非投资建议。

## 项目定位

OKX USDT 永续 · 横截面市场中性多 Agent 系统（规则策略 + 可选 RL）。

- 仓库：`/Users/jiangzhiwei/Documents/tl trading`（包名 `tl_trading`）
- GitHub：私有仓 WhiteCatNa（模型 zip 不入库）

## 技术栈

- Python ≥3.10，src 布局；YAML + pydantic + dotenv
- 数据：ccxt + OKX REST，parquet/npz
- RL：gymnasium + torch + sb3-contrib RecurrentPPO
- 前端：React + Vite + Tailwind + lightweight-charts
- Desk API：FastAPI @ `127.0.0.1:8787`
- UI：`http://127.0.0.1:5173`

## 目录职责

| 路径 | 职责 |
|------|------|
| `src/tl_trading/config.py` | AppConfig、`okx_credentials` |
| `src/tl_trading/data/` | collector、okx_client、storage（raw + panel） |
| `src/tl_trading/features/` | factors、cross_asset、cross_section、pipeline |
| `src/tl_trading/envs/` | PortfolioEnv + 利润主奖励 + 成本感知 rebalance |
| `src/tl_trading/agents/` | MultiAgentSystem；Momentum/MR/Quality/RL/Meta/Risk/Execution/Monitor |
| `src/tl_trading/backtest/` | engine、metrics、attribution |
| `src/tl_trading/paper/` | PaperBroker（张数换算）、RiskManager、PositionBudget |
| `src/tl_trading/dashboard/export.py` | 导出 `logs/dashboard/latest.json` |
| `src/tl_trading/train/` | RecurrentPPO 训练、walk_forward 时间切分 |
| `src/tl_trading/utils/` | `project_market_neutral`、`smooth_weights`、`gate_rebalance`、robust |
| `scripts/` | collect/build/train/backtest/run_system/run_demo_live/desk_api/… |
| `configs/` | default.yaml、agents.yaml、universe.yaml、train_ppo.yaml |
| `tl-desk-ui/` | 多分页前端 App.tsx + CandleChart.tsx |
| `tests/` | pytest |

## 主数据流（不可破坏）

1. `collect_data` → `data/raw/`
2. `build_features` → 对齐 → panel `(T,N,F)` + returns
3. **标签**：`returns[t] = close[t+1]/close[t]-1`；特征只用 ≤t 信息（禁止全样本末段常量写入训练特征，如 `spec_cluster`）
4. **决策**：`features[t]` → 信号 → Meta → Risk/名义预算 → 持有一周期吃 `returns[t]`
5. **成本控制（1H 关键）**：`rebalance_alpha` EMA + `min_rebalance_l1` 门槛（全 bar 调仓会吃光 alpha）
6. **回测**：Execution offline，禁止每 bar 打 ticker
7. **Demo Live**：sync 权益/仓位 → step → hold-gate → 下单 → reconcile → `logs/demo/`

## 关键业务不变量

- **美元中性**：`sum(w)≈0`，`sum(|w|)≈target_gross`（Risk/预算可压低）
- net 敞口 ≈0；`max_weight` 单币帽；可选 USDT 名义 cap（`max_gross/side/name_notional`）
- Funding 默认关；RL 默认关（F 变更后旧 zip 维数校验失败即禁用）
- Paper/Live 默认 `dry_run`；真实 Demo 单需 `--confirm`
- 密钥：`OKX_API_KEY` / `OKX_API_SECRET` / `OKX_API_PASSPHRASE` / `OKX_DEMO=1` 仅 `.env`（gitignore）
- Live：真实权益 sizing（非 cfg 10k 占位）；交易所持仓 L1 hold-gate；默认 **24h** 调仓（`poll_seconds=86400`）；loop 最短 300s；启动 loop 前停旧进程

## 当前经验结论（改策略前先对照）

- 零成本截面动量/残差动量常有 alpha；**5+2bps + 高换手 → 亏损**
- 网格/扫描曾优：`α≈0.18`，`gate≈0.20`；**ir_mom_24** 平滑路径 OOS 强
- `configs/agents.yaml` 当前：**pure momentum**（quality/MR/RL 关），α=0.18 / gate=0.20
- 面板量级：T~9k，N~10，F~70+（以 `build_features` 日志为准）

## 常用命令

```bash
cd "/Users/jiangzhiwei/Documents/tl trading"
source .venv/bin/activate

pytest -q
python scripts/build_features.py --config configs/default.yaml
python scripts/run_system.py --mode backtest --split test --no-rl
cp logs/dashboard/latest.json tl-desk-ui/public/dashboard.json

python scripts/desk_api.py          # :8787
cd tl-desk-ui && pnpm dev --host 127.0.0.1 --port 5173

python scripts/run_demo_live.py --once
python scripts/run_demo_live.py --once --confirm   # 仅模拟
python scripts/run_demo_live.py --loop --confirm   # 默认 24h
```

## 工作方式

1. **先只读勘察**相关文件 → 逻辑核对 → 最小改动 → 跑测试/回测 → 报告
2. 正确性 > 性能 > 美观；兼顾收益与回撤，控制换手
3. 时间切分：禁止打乱时间；用 `walk_forward.single_split`
4. 回测：OOS 逐步决策不得网络 IO
5. 数值：权重 NaN/inf 清理
6. 安全：assert demo；API 仅 `127.0.0.1`；订单名义上下限
7. 行为变更时同步 `docs/FACTORS_AND_REWARD.md` 或 README 关键子弹（若用户未禁）

## 禁止

- 把密钥写进源码/README
- 默认打开主网交易
- 回测路径请求 OKX ticker
- bfill 特征或全样本末段常量写入训练特征
- 大段无关重构炫技
- 未说明正确逻辑就改业务条件

## 输出结构（汇报时）

A. 逻辑核对表（步骤 | 一致/偏差/错误 | 证据路径:符号）  
B. 改动清单（文件 — 行为变化）  
C. 代码（最小 diff）  
D. 验证步骤（pytest / 回测 / 手工）  
E. 残留风险与默认假设  

## 完成定义

测试通过，或给出本机 URL 与操作路径；未跑验证则写「未跑，请执行…」。
