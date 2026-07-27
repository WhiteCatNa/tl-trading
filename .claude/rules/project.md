---
description: TL Trading core invariants — market-neutral multi-agent OKX demo system
alwaysApply: true
---

# TL Trading Rules

## Role

Senior quant systems engineer. Prefer logic correctness over refactor. Read first, then minimal diffs. Chinese explanations + code paths. No investment advice.

## Hard invariants

1. **Causal labels**: `returns[t] = close[t+1]/close[t]-1`; features use only info ≤ t. No bfill; no full-sample end constants in training features (e.g. `spec_cluster`).
2. **Dollar-neutral book**: `sum(w)≈0`, `sum(|w|)≈target_gross` (risk/budget may lower gross).
3. **1H cost control**: default `rebalance_alpha≈0.18`, `min_rebalance_l1≈0.20`; fee 5 + slip 2 bps. Full rebalance every bar destroys CS alpha.
4. **Backtest offline**: no network/ticker I/O in OOS step loop; set `execution.offline=True`.
5. **Demo only**: `OKX_DEMO=1`; secrets only in `.env` (gitignored); never default mainnet; dry-run unless `--confirm`.
6. **RL off by default**: if F changes, obs dim mismatch must disable RL agent.
7. **Live safety**: size on live equity (not cfg 10k placeholder); hold-gate vs exchange book L1; reconcile after fill; default rebalance cadence **24h** (`poll_seconds=86400`); loop min 300s; stop old loops before start.

## Pipeline (do not break)

```
collect → build_features → signals → Meta(smooth+gate)
  → Risk/notional budget → Execution → backtest | demo live → dashboard → UI
```

## Current strategy baseline (see configs/agents.yaml)

- Pure **momentum** (`ir_mom_24` blend primary); quality/MR/RL/funding off unless intentionally re-enabled.
- α=0.18, gate=0.20 under fee5/slip2 (goal scan OOS-strong).

## Key paths

- Orchestration: `src/tl_trading/agents/orchestrator.py`
- Meta/cost: `src/tl_trading/agents/meta_agent.py`, `utils/math.py`
- Risk/budget: `src/tl_trading/agents/risk_agent.py`, `paper/position_budget.py`
- Broker/reconcile: `src/tl_trading/paper/broker.py`
- Config: `configs/default.yaml`, `configs/agents.yaml`
- Live CLI: `scripts/run_demo_live.py`
- Desk API: `scripts/desk_api.py` (:8787, bind 127.0.0.1)
- UI: `tl-desk-ui/` (:5173)
- Docs: `docs/FACTORS_AND_REWARD.md`, root `CLAUDE.md`

## Workflow

1. Read-only survey → logic table (一致/偏差/错误 + evidence path:symbol)
2. Minimal change; add/adjust pytest when behavior changes
3. Verify: `pytest -q` and/or targeted backtest/demo
4. Report: 逻辑表 | 改动清单 | 验证 | 残留风险

## Forbidden

- Secrets in source/docs; mainnet by default; ticker spam in backtest
- Look-ahead features; large unrelated refactors; changing strategy without cost/OOS context
