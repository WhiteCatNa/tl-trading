# v2.2 研究读数去熔断 / 门禁修正 / 危机窗回测 / 增量拉数（2026-08-16）

## 正确逻辑
1. **研究路径 path-kill**：审计与消融用 MDD 15% / 日亏 10%，并清掉 USDT 名义 cap。`configs/agents.yaml` live 仍是 5% / 3%。具名危机窗再关掉 path-kill，测书本身。
2. **覆盖门禁**：`required_days = 1825`（5×365），**不**跟 `lookback_days=1900` 绑死。OOS 份额允许 `n_folds` 根整数截断（0.29994 算过 30%）。
3. **面板约定**：pipeline 丢掉无下一根收盘的末 bar 后，末行收益可以非 0。短暂 1H 缺口（≤24 次）记入报告但不否决 `coverage.valid`。
4. **历史压力**：对全样本时间戳做孤立 `run_window_backtest`（Luna/FTX/2024-08 等），不再切片最近 30% OOS 收益。2020 若不在面板内则 fail-closed。
5. **拉数**：`collect_data` 默认增量合并已有 parquet（`--full` 才从头拉）。然后 `build_features`。

---

# v2.1 入口自洽 / 门禁分层 / VaR 缩仓（2026-08-16）

## 正确逻辑
1. **单一 SystemConfig 工厂** `system_from_yaml`：`run_system` / `run_demo_live` / `paper_trade` / `desk_api` / `retrain_pipeline` / audit 共用。`enable_volatility` 不再只在审计路径生效。
2. **发布 hard_gates**（`all_gates_pass`）：覆盖、换手、IC、Sharpe>0、最差折>-5%、yaml 声明 ≥3 策略时才检查三策略在跑。
3. **aspirational_gates**（不阻断）：CAGR 24%、每折年化 30%、Sharpe≥2.5、MDD≤5%、期权数据、历史压力窗。无期权数据不得把该项标 True。
4. **VaR**：滚动窗 95% 小时损失超限 → 缩仓 `[0.25,1]`，**不是**永久 kill。Kill 仍只留给日亏 / MDD / 连续错误。
5. **审计决策步长**：`run_window_backtest(..., decision_stride=24)` 对齐 live 24h；默认 stride=1 仍是 1H 研究路径。
6. **消融**：`python scripts/run_ablation.py` 写 `logs/research/ablation.json`（A0–A5 × 1h/24h）。**未跑完消融前不要把 yaml 当新最优书。**

---

# 为什么亏钱？（诊断结论 · 2026-07-21）

## 根因（已用数据钉死）

| 现象 | 数据 |
|------|------|
| **零成本** resid_mom 截面多空 OOS | **+14.4%**，Sharpe ~7 |
| **含 5+2 bps 成本**、每 bar 全调仓 | **−5.4%**，换手 ~0.28 |
| 含义 | **有截面 alpha，被换手成本吃光** |

每小时 L1 换手 ≈ 0.28 → 约 2 bps 单边成本 × 0.28 ≈ **每 bar 5–7 bps 摩擦**，累计压过因子溢价。

**不是**「完全没信号」，而是 **交易频率 / 再平衡方式与 1H 因子半衰期不匹配**。

## 正确逻辑（已落地 · 当前最优书）

1. **目标仓位**仍由因子给出（默认 pure **ir_mom_24** 动量，美元中性）
2. **实际下单仓位** = EMA 平滑（`rebalance_alpha=0.18`）× **小变动不调**（`min_rebalance_l1=0.20`）
   成本假设固定 **fee 5 bps + slip 2 bps**（与 backtest / train / paper 一致）
3. 质量 / 均值回归 / RL / funding **默认关闭**（OOS 扫描下 pure mom 更优）
4. Live 轮询默认 **24h**（`paper.poll_seconds=86400`）；1H 只是评估节奏，gate 控制实际动仓
5. RL 训练 Env 使用同一套 α×gate，避免学出无法执行的仓位

验收（goal scan · fee5/slip2）：`ir_mom_24` α=0.18 gate=0.20 → OOS Sharpe ~6.5、换手 ~0.036。
配置：`configs/agents.yaml` + `configs/default.yaml`。

---

# 动态 Agent 配权（动量 / 质量 / 均值回归）

## 正确逻辑
对 `momentum`、`quality`、`mean_reversion`：
1. 记录每步归因 PnL 到滚动窗 `dyn_window`（默认 48 根 1H）
2. 得分 = 窗内累计收益 + 0.20 × 类夏普 − tax × churn_proxy × len（MR tax 更高）
3. `softmax(τ · score)` 得到 trio 内相对权重（τ=`dyn_temperature`）
4. 映射回 trio 的 prior 总质量，并夹在 `[floor, ceil] × mass` 后归一
5. 再乘 confidence、EWMA、Regime、多样性惩罚
6. **归因**：`update_performance` 用 **unit-gross 原始 agent PnL** 排名；step log 输出 **mix 加权贡献**

配置：`configs/agents.yaml` → `dynamic_mix` / `dyn_window` / `dyn_temperature`

---

# 新增单币因子（因果 rolling）

| 字段 | 含义 |
|------|------|
| `mom_accel` | 动量加速度 mom_24 − mom_72 |
| `ret_skew_48` | 收益偏度（彩票/崩塌非对称） |
| `ret_ac1_24` | 滞后 1 自相关（趋势 vs 震荡） |
| `vol_ratio` / `neg_vol_ratio` | 短/长波动比（扩张/压缩） |
| `range_pos_48` | 48h 区间位置 |
| `range_compress` | 区间收窄（挤压） |
| `vpt_mom_24` | 量价趋势动量 |
| `up_vol_share` | 上涨 bar 成交量占比 |
| `efficiency_24` | Kaufman 效率比 |

### 第三批（风险调整 / 结构 · 2026-07-21）

| 字段 | 含义 |
|------|------|
| `ir_mom_24` / `ir_mom_72` | 风险调整动量 mom/vol |
| `rev_strength` | 波动缩放短期反转 −r/σ |
| `gk_vol` / `neg_gk_vol` | Garman–Klass 波动 |
| `body_ratio` / 影线 | K 线实体与影线 |
| `oc_ret` | 开收收益 |
| `mom_skip` | 跳过中期长动量 |
| `breakout_48` | 距 48h 高点 |
| `liq_mom_24` | 动量×流动性 |
| `trend_intensity` | \|mom\|/vol |

当前面板约 **F=73**（无 `spec_cluster`）。F 变更后需重训 RL。`ir_mom_24` 平滑路径 OOS 研究窗表现突出。

---

# 为什么之前结果很差？

## 1. 样本严重不足
- 对齐后只有约 800 根 1H K 线（~1 个月），OOS 仅 ~70 根
- 任何 Sharpe 在这么短窗口上都不具统计意义，噪声会主导
- **对策**：拉 1–2 年历史（`lookback_days: 730`），保证 T ≫ 特征数

## 2. 训练只是冒烟
- 之前 20k timesteps，LSTM-PPO 几乎没学到结构
- **对策**：至少 3e5–1e6 steps + 自定义截面注意力编码器

## 3. Funding 噪声
- 资金费率在截面上经常稀疏/同向，易变成噪声因子
- **对策**：默认 `use_funding: false`，FundingAgent 关闭

## 4. 奖励函数与目标错位
- 旧奖励几乎只是 pnl − 小换手，对回撤/夏普不敏感
- **对策**：利润为主 + 回撤惩罚 + 滚动夏普差分 + 亏损非对称惩罚 + 残差动量对齐 soft bonus

## 5. 因子过浅
- 仅 8 个原始技术量
- **对策**：引入类权益多因子映射（见下）

---

# v1.0 发布审计与决策溯源（2026-07-23）

## 正确逻辑
1. **多窗 OOS**：`expanding_oos_windows` 按时间切出连续、无重叠的测试块（旧→新），禁止打乱。
2. 每个窗口在 **offline** 下重跑 Meta→Risk→Execution；研究路径清零 USDT 名义 cap（与 `run_system --mode backtest` 一致）。
3. **因子 IC**：`rank_ic_series(features[t], returns[t])` — 与交易标签同一因果（禁止对 `returns[t+1]` 再错位）。
4. **DecisionJournal**：live / `step` 写入 `logs/journal/decisions.jsonl` + `*_latest.json`；全量回测默认关 journal（`journal_backtest` 才开）。
5. Desk API：`GET /api/audit` · `GET /api/journal` · `GET /api/version`。

## 命令
```bash
python scripts/run_release_audit.py
# 或
python scripts/run_system.py --mode audit
```

输出：`logs/audit/latest.json`（summary / windows / factor_ic_top / pass_gate）。

## 包版本
`tl-trading` **1.0.0**（`pyproject.toml` + `tl_trading.__version__`）。

---

# v1.1 策略书 IC 诊断 + Desk 研究页（2026-07-23）

## 正确逻辑
1. **book_factor_ic**：对 `MomentumAgent` blend 列表（`ir_mom_24`…）逐项算最近 OOS 窗 rank IC，权重与 `signals.py` 一致。
2. **blend_ic**：同一权重合成截面分数后再算 IC（交易信号的 IC，不是全库最强因子）。
3. **fold_primary_ic**：`ir_mom_24` 在每一 OOS 窗的 mean IC，暴露折间稳定性。
4. Desk **研究**页：多窗收益/夏普图、门禁、book IC 表、journal 表；顶栏显示 `v*` + audit pass。
5. `/api/system.release` / `/api/version` 嵌入 audit 摘要。

## 门禁（soft）
- `mean_sharpe_gt_0` · `min_return_gt_m5pct` · `turnover_controlled` · `blend_ic_non_negative`（≥ −0.02）

包版本 **1.1.0**。

---

# v1.2 Desk 触发审计 / Journal 种子（2026-07-23）

## 正确逻辑
1. **`POST /api/audit/run`**：进程内后台线程跑 `build_release_audit`（offline、无下单）；`_AUDIT_LOCK` 单飞；folds 夹在 1–4。
2. **`GET /api/audit/status`**：轮询 running / error / all_gates_pass。
3. **`POST /api/journal/seed`**：offline 末 bar `step` 写入 `logs/journal/decisions.jsonl`（`offline_execution=True`，dry_run）。
4. UI 研究页：**运行审计** / **写入 Journal** 按钮 + 4s 轮询状态。
5. 绑定仍仅 `127.0.0.1`；不暴露主网、不默认 confirm。

包版本 **1.2.0**。

---

# v1.3 鲁棒性硬化（2026-07-23）

## 正确逻辑
1. **`project_market_neutral` / smooth / gate**：非有限值 → 0，禁止 NaN 污染整本账。
2. **Meta**：packet 入门清洗；`prior≤0` 全灭时 **空 mix + flat book**，禁止对 disabled agent 均分。
3. **Execution**：无 `setup` 时自愈 `current_weights`，禁止裸 `assert` 打穿 live 循环。
4. **Orchestrator.step**：t 越界安全返回；单 agent `generate` 异常 → 零权重 packet，不炸 bar。
5. **Journal**：进程内锁 + 非有限值清理。
6. **attribution**：ret/weights 有限化，长度不对齐取 min。

回归：`tests/test_robustness_v13.py`。包版本 **1.3.0**。

---

# v1.4 切分/名义/券商边界（2026-07-23）

## 正确逻辑
1. **`single_split`**：恒有 `0 ≤ train_end ≤ val_end ≤ test_end = n`；短面板 floor 随 n 缩放，禁止 train=30 > n=5。
2. **`run_backtest` 空窗**：`start ≥ end` 时返回空 metrics，不进 for 循环。
3. **`apply_position_budget`**：equity ≤0 / NaN → **零仓**（禁止用 1e-12 把名义放大到天文数字）。
4. **`rebalance_to_weights`**：live 拒绝无效 equity；dim 不匹配 pad/truncate + warning；空 symbols → `[]`。
5. **`journal/seed`**：panel 过短 400；异常 500 包装。

回归：`tests/test_robustness_v14.py`。包版本 **1.4.0**。

---

# v1.5 权益路径与名义换算硬化（2026-07-23）

## 正确逻辑
1. **`RiskAgent.on_step_return`**：忽略 NaN/inf/|r|>10 的 bar，防止 equity 永久 NaN 失效日亏熔断。
2. **`contracts_to_weights`**：equity≤0/NaN → 全零权重（禁止 `1e-8` 分母放大）。
3. **`RiskAgent.filter`**：空权重 → `allowed=False` + reason。
4. **回测/审计 step_pnl**：returns/funding/weights 有限化后再累加。
5. **`bars_per_calendar_day`**：空串默认 24；永不返回 0。

回归：`tests/test_robustness_v15.py`。包版本 **1.5.0**。

---

# v1.6 指标/置信度/权益接口硬化（2026-07-23）

## 正确逻辑
1. **`max_drawdown` / `sharpe` / `sortino` / `compute_metrics`**：丢弃非有限样本，输出恒有限（无 NaN 污染 dashboard）。
2. **`_safe_conf`**：空/全 NaN → 0.05 地板。
3. **`ExecutionAgent.set_equity`**：拒绝 ≤0 / NaN，保留原 equity。
4. **`RiskManager`**：非有限 equity → 拒绝交易；非有限 weights → reason。

回归：`tests/test_robustness_v16.py`。包版本 **1.6.0**。

---

# v2.0.0 发布流水线（2026-07-23）

## 正确逻辑
1. **`build_release_manifest`**：聚合 pytest 状态、panel 元数据、多窗 audit、journal 行数 → `logs/release/latest.json`。
2. **`release_gates`**：pytest_ok · audit_present · audit_all_gates_pass · **n_folds≥2** · panel_present。
3. **Dashboard 嵌入**：`export_dashboard_payload` / `embed_audit_into_dashboard` 写入 `release_audit` + `package_version`。
4. **CLI**：`python scripts/run_release_2.py`（pytest → 4 窗 audit → manifest → 可选 copy UI）。
5. **API**：`GET /api/health` 聚合 demo/keys/audit/release；`GET /api/release` 读 manifest。
6. **`run_system --mode release`**：audit + manifest（不含 pytest）。

包版本 **2.0.0**。研究/模拟 only · 非投资建议。

---

# 从「金融巨鳄」因子体系映射到加密横截面

无财报时，用价格/量/截面可构造的近似：

| 经典来源 | 加密实现 | 字段 |
|---------|---------|------|
| 动量 (Jegadeesh–Titman / AQR) | 多周期动量 + 剔除近 1h | `mom_6/24/72/168`, `mom_24_ex1` |
| 短期反转 | 1h 收益反转 | `ret_1` |
| 低波动 (BAB) | 负波动截面 | `neg_vol`, `dvol_24` |
| 流动性 (Amihud) | 非流动性与其负向 | `amihud`, `neg_amihud` |
| 质量 / 路径 | 趋势一致性、回撤深度 | `trend_consistency`, `dd_48` |
| 残差动量 (相对市场) | 对 BTC 回归残差动量 | `resid_mom_24/72` |
| 相对强弱 | 相对等权宇宙 | `rel_str_24/72` |
| 联动 / 领先滞后 | β、相关、滞后敏感 | `beta_mkt`, `corr_mkt`, `lag_mkt_sens` |

---

# 多币种同一时间 K 线的「潜在联系」怎么刻画？

## A. 已实现（截面 + 锚定 BTC）
1. **共同市场因子**：每币对 BTC 滚动 β / 相关
2. **特质动量**：`r - β r_BTC` 再累加 → 残差动量（剥离大盘后的独立走势）
3. **相对强弱**：相对等权宇宙的超额收益
4. **领先滞后**：与 BTC 滞后 1 根的滚动相关（跟随/领先结构）
5. **截面标准化**：所有因子做 CS z-score，网络只看相对强弱

## B. 已实现的币间联系增强（cross_asset.py）
1. **滚动 PCA**：`pca_load_1..3` / `pca_score_*` / `pca_idio`（统计共同因子 + 特质残差）
2. **同步跳跃**：`jump_z` / `cojump_frac` / `sync_up_frac` / `cojump_agree`
3. **相关图特征**：`corr_degree` / `avg_corr` / `nbr_resid_avg` / `graph_resid` / `cluster_id`
4. **量能同步**：`vol_share` / `vol_sync_z` / `mkt_vol_z` / `cs_ret_disp` / `vol_conf_mom`
5. **Risk 簇压缩**：高相关簇总敞口封顶（`compress_weights_by_corr`）
6. **相关热力图**：`corr_snapshot` 仅写入 `*_factors.json` 供 UI，**不进训练特征**

### 绝对规则：禁止前视结构特征
- **禁止**把全样本末段 spectral cluster 写成常量列 `spec_cluster` 灌入历史 bar。
- 热力图 / 簇展示只做 meta；若将来要训练簇特征，必须用 **滚动** 相关窗按 t 计算。

## C. 仍可增强
1. 完整 GNN 消息传递
2. 滚动谱聚类作为因果特征
3. 部分币 mask（固定 N，缺测 mask）

## C. 数据层
- 同一 `ts` 内连接对齐，保证「同一时间」
- 拉长历史：`python scripts/collect_data.py --lookback-days 730`
- 缺币时 inner join 会截断——可改为「最少 N 币可用 + mask」提升样本

---

# 奖励设计（当前）

```
r = pnl                          # 主目标：赚钱
  - λ_to * turnover              # 惩罚空转
  - λ_dd * (ΔDD + 0.25*DD)       # 惩罚回撤恶化与高水位回撤
  + λ_sh * Δ rolling_sharpe      # 奖励提升滚动夏普
  - λ_loss * max(0, -pnl)        # 非对称亏损惩罚
  + λ_fa * align(w, resid_mom)   # 软对齐盈利因子方向
```

利润项未缩放压制，因此「最大的奖励仍是盈利」。

---

# 建议操作顺序

```bash
# 1) 拉长历史
python scripts/collect_data.py --lookback-days 730

# 2) 重建因子面板
python scripts/build_features.py

# 3) 训练 RL（自定义截面编码器）
python scripts/train.py --config configs/train_ppo.yaml --timesteps 300000 --custom-extractor

# 4) 多 Agent 回测（无 funding）
python scripts/run_system.py --mode backtest --split test

# 5) 刷新前端
cp logs/dashboard/latest.json tl-desk-ui/public/dashboard.json
```
