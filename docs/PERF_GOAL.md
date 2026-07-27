# 性能目标 GOAL-1

- **指标**：四窗离线 release audit 的端到端运行时间。
- **基线**：`/usr/bin/time -p .venv/bin/python scripts/run_release_audit.py --config configs/default.yaml --agents-config configs/agents.yaml --folds 4 --test-frac 0.08 --min-train 800`，2026-07-28 macOS 本机 `real 5.00s`。
- **目标值**：`real <= 4.00s`（至少减少 20%）。
- **时限**：本会话。
- **范围**：`src/tl_trading/research/ic.py` 的 OOS 截面 rank-IC 统计；保持 `features[t]` 对 `returns[t]` 的现有因果契约。
- **非目标**：不改变特征、交易信号、Meta/Risk/Execution 行为；不削减审计折数或降低发布门禁。

## 测量约束

使用同一数据面板、相同四折参数与同一 Python 虚拟环境；同时运行研究审计测试和完整 pytest，比较统计结果保持一致。
