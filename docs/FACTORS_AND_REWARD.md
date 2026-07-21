# 为什么亏钱？（诊断结论 · 2026-07-21）

## 根因（已用数据钉死）

| 现象 | 数据 |
|------|------|
| **零成本** resid_mom 截面多空 OOS | **+14.4%**，Sharpe ~7 |
| **含 5+2 bps 成本**、每 bar 全调仓 | **−5.4%**，换手 ~0.28 |
| 含义 | **有截面 alpha，被换手成本吃光** |

每小时 L1 换手 ≈ 0.28 → 约 2 bps 单边成本 × 0.28 ≈ **每 bar 5–7 bps 摩擦**，累计压过因子溢价。

**不是**「完全没信号」，而是 **交易频率 / 再平衡方式与 1H 因子半衰期不匹配**。

## 正确逻辑（已落地）

1. **目标仓位**仍由因子/Meta 给出（美元中性）  
2. **实际下单仓位** = EMA 平滑（`rebalance_alpha≈0.18`）+ **小变动不调**（`min_rebalance_l1≈0.12`）  
3. 压低高换手 agent 先验（均值回归 1H 全调仓有毒）  
4. RL 训练 Env 使用**同一套**平滑/门控，避免学出无法执行的仓位  

验收：OOS 换手从 ~0.25–0.28 降到 ~0.05–0.07，规则多 Agent 净收益转正。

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
