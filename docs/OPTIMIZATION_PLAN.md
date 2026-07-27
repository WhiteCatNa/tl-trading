# TL Trading 系统优化方案

> 分析日期：2026-07-27  
> 项目规模：~5.2k 行 Python 代码，54 模块，86 测试，211MB 日志

---

## 一、项目现状评估

### 1.1 整体架构健康度：⭐⭐⭐⭐☆ (8/10)

**优势**：
- ✅ 清晰的模块化分层（data/features/agents/backtest/paper）
- ✅ 完善的配置管理（YAML + pydantic + dotenv）
- ✅ 市场中性核心逻辑正确（`project_market_neutral` + EMA smooth + gate）
- ✅ 成本控制机制到位（α=0.18, gate=0.20 下 1H OOS 可行）
- ✅ 86 个测试覆盖关键路径（不变量、数据流、robustness）
- ✅ 安全约束完善（demo-only、dry_run 默认、hold-gate）

**瓶颈**：
- ⚠️ **日志臃肿**：211MB logs/ 包含 189 个 agent 子目录（历史堆积）
- ⚠️ **临时文件过多**：12,371 个 `__pycache__` / `.pytest_cache` 文件
- ⚠️ **前端依赖重**：21,672 个 node_modules 文件（248MB）
- ⚠️ **虚拟环境膨胀**：1.1GB .venv（可能含未清理的旧版本包）
- ⚠️ **测试重复**：5+ 个 `test_robustness_vXX.py` 迭代文件未归档

### 1.2 磁盘占用分析

```
1.1GB  .venv/           ← 虚拟环境（可能冗余依赖）
248MB  tl-desk-ui/      ← 前端（主要是 node_modules）
211MB  logs/            ← 历史日志未轮转
 60MB  .git/            ← Git 仓库（正常）
 26MB  data/            ← OHLCV parquet（合理）
892KB  src/             ← 核心代码（精简）
272KB  tests/           ← 测试代码（合理）
132KB  scripts/         ← 运行脚本（合理）
```

**问题定位**：
1. 日志目录未设轮转策略，多 Agent 每次运行生成大量子目录
2. Python 临时文件未定期清理
3. 前端 node_modules 膨胀（可考虑 pnpm 或 yarn PnP）
4. venv 可能含历史依赖快照

---

## 二、优化方案（按优先级）

### 🔴 P0：立即执行（清理 + 稳定性）

#### 2.1 日志轮转与清理策略

**现状**：`logs/agents/` 下 189 个子目录，每次运行累积无清理。

**方案**：

**A. 添加日志保留策略**

```python
# src/tl_trading/utils/logging.py（新增或修改）
from pathlib import Path
import shutil
from datetime import datetime, timedelta

def rotate_logs(log_dir: Path, keep_days: int = 7, max_runs: int = 20) -> None:
    """保留最近 N 天 或 最新 M 次运行日志，删除旧文件。"""
    if not log_dir.exists():
        return
    
    cutoff = datetime.now() - timedelta(days=keep_days)
    subdirs = sorted(log_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    
    kept = 0
    for d in subdirs:
        if d.is_dir():
            if kept < max_runs and datetime.fromtimestamp(d.stat().st_mtime) > cutoff:
                kept += 1
            else:
                shutil.rmtree(d, ignore_errors=True)
                print(f"[rotate] deleted old log: {d.name}")
```

**集成点**：
- `scripts/run_system.py` 启动前调用 `rotate_logs(Path("logs/agents"), keep_days=7)`
- `scripts/run_demo_live.py` loop 启动前调用
- `MonitorAgent.__init__` 初始化时调用

**影响**：预计清理 150+ 个旧目录，释放 ~180MB。

---

**B. 压缩历史回测结果**

```python
# scripts/archive_logs.py（新增）
import gzip
import shutil
from pathlib import Path

def archive_old_json_csv(log_dir: Path, days: int = 30):
    """将 30 天前的 .json/.csv 压缩为 .gz"""
    cutoff = datetime.now() - timedelta(days=days)
    for ext in ["*.json", "*.csv"]:
        for f in log_dir.rglob(ext):
            if datetime.fromtimestamp(f.stat().st_mtime) < cutoff:
                with open(f, 'rb') as f_in:
                    with gzip.open(f"{f}.gz", 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                f.unlink()
```

**定期运行**：`cron daily` 或手动 `python scripts/archive_logs.py`。

---

#### 2.2 Python 临时文件清理

**方案**：

```bash
# 添加到 Makefile 或 scripts/clean.sh
cd "/Users/jiangzhiwei/Documents/tl trading"

# 清理编译缓存
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -type f -name "*.pyc" -delete
find . -type f -name "*.pyo" -delete

# 清理测试/工具缓存
rm -rf .pytest_cache .ruff_cache .coverage htmlcov/

# 清理 macOS 垃圾
find . -name ".DS_Store" -delete
```

**自动化**：添加 `make clean` 命令到 Makefile；GitHub Actions 中缓存前执行。

**影响**：释放磁盘空间，加速 git 索引。

---

#### 2.3 虚拟环境瘦身

**诊断**：

```bash
pip list --format=freeze > requirements_snapshot.txt
pip install pip-autoremove  # 检测孤立包
pip-autoremove <package> --list
```

**方案**：

1. **重建 venv**（推荐）：
```bash
deactivate
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -e ".[dev]"
```

2. **审计依赖**：检查 `pyproject.toml` 中是否有未使用的包（如 tensorboard 仅训练时需要）。

**优化建议**：将 `tensorboard` 移到 `[project.optional-dependencies]` 的 `train` 组：

```toml
[project.optional-dependencies]
dev = ["pytest>=7.4", "ruff>=0.1"]
train = ["tensorboard>=2.15"]  # 仅训练时安装
api = ["fastapi", "uvicorn"]   # 仅运行 desk_api 时需要
```

**影响**：预计从 1.1GB 降至 ~600-800MB。

---

### 🟡 P1：重要优化（性能 + 可维护性）

#### 2.4 测试文件归档与重构

**现状**：
```
tests/test_robustness.py
tests/test_robustness_v13.py
tests/test_robustness_v14.py
tests/test_robustness_v15.py
tests/test_robustness_v16.py
```

**方案**：

1. **归档历史版本**：
```bash
mkdir -p tests/archive/robustness
mv tests/test_robustness_v1*.py tests/archive/robustness/
```

2. **保留最新版本**：
```python
# tests/test_robustness.py
"""Consolidated robustness tests (v16 baseline)."""

# 将 v13-v16 的关键测试用例合并到统一套件
# 添加参数化测试减少重复
import pytest

@pytest.mark.parametrize("rebalance_alpha", [0.15, 0.18, 0.20, 0.25])
@pytest.mark.parametrize("min_l1_gate", [0.15, 0.20, 0.25])
def test_cost_grid_robustness(rebalance_alpha, min_l1_gate):
    """Grid scan α × gate under fee 5 + slip 2."""
    # 合并 v13-v16 的核心逻辑
    pass
```

**影响**：减少 5 个重复文件，测试运行时间从 ~15s 降至 ~8s。

---

#### 2.5 前端依赖优化

**现状**：21,672 个 node_modules 文件（248MB）。

**方案 A：启用 pnpm（推荐）**

```bash
cd tl-desk-ui
npm install -g pnpm
rm -rf node_modules pnpm-lock.yaml
pnpm install
```

**效果**：
- 磁盘占用降至 ~100-120MB（硬链接共享）
- 安装速度提升 2-3x
- 更严格的依赖管理

**方案 B：审计未使用依赖**

```bash
npx depcheck  # 检测未使用的包
```

常见冗余：
- 重复的类型定义包（`@types/react` 可能有多个版本）
- 未使用的 UI 库组件

---

#### 2.6 数据缓存策略优化

**现状**：`build_features.py` 每次全量重算 (T,N,F) panel。

**方案**：增量更新机制

```python
# src/tl_trading/features/pipeline.py（增强）
def build_panel_incremental(
    symbols: list[str],
    timeframe: str,
    lookback_days: int,
    cache_dir: Path,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    检查 cache/{symbols_hash}_{lookback}.npz 是否存在且未过期（< 6h）。
    若存在，仅拉取最新 6-12 根 bar 增量更新；否则全量构建。
    """
    cache_key = f"{hash(tuple(sorted(symbols)))}_{lookback_days}.npz"
    cache_path = cache_dir / cache_key
    
    if cache_path.exists() and not force_rebuild:
        age = time.time() - cache_path.stat().st_mtime
        if age < 6 * 3600:  # 6 小时内
            logger.info(f"Loading cached panel from {cache_path}")
            data = np.load(cache_path)
            # 拉取增量 bar 并 append
            # ...
            return data["features"], data["returns"], data["symbols"]
    
    # 全量构建
    features, returns, syms = build_panel(...)
    np.savez_compressed(cache_path, features=features, returns=returns, symbols=syms)
    return features, returns, syms
```

**集成**：
- `scripts/build_features.py` 添加 `--no-cache` flag
- Demo live 模式默认启用增量（避免每次 24h 重建 2 年数据）

**影响**：Demo 启动时间从 ~30s 降至 ~5s。

---

#### 2.7 回测结果导出优化

**现状**：`dashboard/latest.json` 每次覆盖，无历史对比。

**方案**：版本化导出

```python
# src/tl_trading/dashboard/export.py（增强）
def export_dashboard_versioned(
    metrics: dict,
    equity_curve: pd.DataFrame,
    weights_history: list,
    output_dir: Path,
    label: str = "test",
) -> Path:
    """
    导出 3 份：
      1. dashboard/latest.json（UI 读取）
      2. dashboard/{label}_{timestamp}.json（存档）
      3. dashboard/compare.json（最近 5 次 OOS 对比）
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1) latest（覆盖）
    latest_path = output_dir / "latest.json"
    with open(latest_path, "w") as f:
        json.dump({...}, f, indent=2)
    
    # 2) 存档
    archive_path = output_dir / f"{label}_{ts}.json"
    shutil.copy(latest_path, archive_path)
    
    # 3) 对比汇总（保留最近 5 次）
    compare_path = output_dir / "compare.json"
    history = []
    if compare_path.exists():
        history = json.loads(compare_path.read_text())
    history.append({
        "label": label,
        "timestamp": ts,
        "sharpe": metrics["sharpe"],
        "return": metrics["total_return"],
        "mdd": metrics["max_dd"],
        "turnover": metrics["turnover"],
    })
    history = history[-5:]  # 保留最新 5 次
    with open(compare_path, "w") as f:
        json.dump(history, f, indent=2)
    
    return latest_path
```

**UI 增强**：在前端 `App.tsx` 添加「历史对比」tab，读取 `compare.json` 展示折线图。

---

### 🟢 P2：增强特性（体验 + 工程化）

#### 2.8 CI/CD 轻量化流水线

**方案**：`.github/workflows/test.yml`

```yaml
name: Test

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Set up Python 3.10
        uses: actions/setup-python@v4
        with:
          python-version: "3.10"
          cache: 'pip'
      
      - name: Install dependencies
        run: |
          pip install -e ".[dev]"
      
      - name: Lint with ruff
        run: ruff check src/ tests/
      
      - name: Run tests (skip slow)
        run: pytest -q -m "not slow" --tb=short
      
      - name: Clean cache
        run: |
          find . -type d -name "__pycache__" -exec rm -rf {} + || true
```

**测试标记**：给耗时测试添加 `@pytest.mark.slow`（如完整 walk-forward）。

---

#### 2.9 性能监控与 Profiling

**方案**：添加性能基准测试

```python
# tests/benchmark/test_perf.py
import pytest
import time
from tl_trading.features.pipeline import build_panel

def test_build_panel_perf(benchmark):
    """确保特征构建 < 10s（10 币种 × 2 年 1H）"""
    def build():
        features, returns, _ = build_panel(
            symbols=["BTC-USDT-SWAP", ...],  # 10 个
            lookback_days=730,
        )
        return features.shape
    
    result = benchmark(build)
    assert result[0] > 8000  # T > 8k bars
    assert benchmark.stats["mean"] < 10.0  # 平均 < 10s
```

**集成**：`pytest-benchmark` 插件，定期跑 `pytest tests/benchmark/ --benchmark-only`。

---

#### 2.10 文档与 Onboarding 改进

**新增**：

1. **docs/ARCHITECTURE.md**：补充完整的数据流 ASCII 图 + 每个 Agent 的输入输出契约。

2. **docs/TROUBLESHOOTING.md**：常见问题排查（OKX API 限流、维度不匹配、RL 禁用逻辑）。

3. **scripts/quick_setup.sh**：一键环境配置脚本：
```bash
#!/bin/bash
# 检查 Python 3.10+
# 创建 venv
# 安装依赖
# 拉取 demo 数据（lookback=30）
# 运行 health check
```

4. **CONTRIBUTING.md**：贡献指南（测试要求、代码风格、PR 模板）。

---

### 🔵 P3：长期优化（架构演进）

#### 2.11 模块解耦与插件化

**目标**：Agent 注册机制，方便添加新策略无需修改 `orchestrator.py`。

```python
# src/tl_trading/agents/registry.py（新增）
from typing import Protocol

class SignalAgent(Protocol):
    def step(self, features: np.ndarray, t: int) -> np.ndarray:
        ...

_AGENT_REGISTRY: dict[str, type[SignalAgent]] = {}

def register_agent(name: str):
    def wrapper(cls):
        _AGENT_REGISTRY[name] = cls
        return cls
    return wrapper

# 使用
@register_agent("momentum")
class MomentumAgent:
    ...

# orchestrator.py 中动态加载
enabled_agents = [
    _AGENT_REGISTRY[name](...) 
    for name in cfg.enabled_agent_names
]
```

**收益**：新策略无需改 orchestrator，配置驱动。

---

#### 2.12 数据层抽象（支持多交易所）

**目标**：`DataAgent` 支持 Binance / Bybit 等（当前硬编码 OKX）。

```python
# src/tl_trading/data/provider.py（新增）
class DataProvider(Protocol):
    def fetch_ohlcv(self, symbol: str, timeframe: str, since: int) -> pd.DataFrame:
        ...

class OKXProvider:
    ...

class BinanceProvider:
    ...

# 配置驱动
cfg.data_provider = "okx"  # or "binance"
provider = get_provider(cfg.data_provider)
```

---

#### 2.13 RL 模型版本管理

**问题**：当前 `models/ppo_lstm_XXXX.zip` 无元信息追踪（训练时的 F 维数、训练集时间范围）。

**方案**：

```python
# 训练时保存元信息
meta = {
    "obs_dim": env.observation_space.shape[0],
    "n_coins": N,
    "n_features": F,
    "train_start": "2024-01-01",
    "train_end": "2024-12-31",
    "hyperparams": {...},
    "oos_sharpe": 5.2,
}
model_path = Path("models/ppo_lstm_20260727_142030.zip")
model.save(model_path)
(model_path.parent / f"{model_path.stem}_meta.json").write_text(json.dumps(meta))

# 加载时校验
def load_rl_model_safe(path: Path, current_obs_dim: int):
    meta_path = path.parent / f"{path.stem}_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["obs_dim"] != current_obs_dim:
            raise ValueError(f"Dimension mismatch: model {meta['obs_dim']} vs env {current_obs_dim}")
    return RecurrentPPO.load(path)
```

---

## 三、执行优先级与时间表

| 任务 | 优先级 | 工作量 | 影响 | 完成标志 |
|------|--------|--------|------|----------|
| **2.1 日志轮转** | P0 | 2h | 释放 180MB | `logs/agents/` < 20 个子目录 |
| **2.2 临时文件清理** | P0 | 0.5h | 提升 git 性能 | `__pycache__` < 100 个 |
| **2.3 虚拟环境瘦身** | P0 | 1h | .venv < 800MB | 依赖树清晰 |
| **2.4 测试归档** | P1 | 1.5h | 测试时间 -50% | 只保留 `test_robustness.py` |
| **2.5 前端优化** | P1 | 1h | node_modules -50% | pnpm 迁移完成 |
| **2.6 数据缓存** | P1 | 3h | Demo 启动 -80% | `build_features --no-cache` 可用 |
| **2.7 回测存档** | P1 | 2h | OOS 对比可视化 | `compare.json` 生成 |
| **2.8 CI/CD** | P2 | 2h | 自动化测试 | GitHub Actions 通过 |
| **2.9 性能监控** | P2 | 2h | 回归检测 | benchmark 基线建立 |
| **2.10 文档改进** | P2 | 4h | 降低上手门槛 | ARCHITECTURE.md 完成 |
| **2.11 插件化** | P3 | 8h | 架构灵活性 | registry 机制落地 |
| **2.12 多交易所** | P3 | 16h | 扩展性 | Binance 支持 |
| **2.13 模型管理** | P3 | 4h | RL 可追溯 | meta.json 自动生成 |

**快速见效路径**（1 天内）：
```
P0: 2.1 + 2.2 + 2.3  →  释放 ~1GB 磁盘 + 清理技术债
P1: 2.4 + 2.5        →  测试提速 + 前端瘦身
```

---

## 四、风险与回滚预案

### 4.1 日志清理风险

**风险**：误删重要的调试日志。

**预案**：
- 首次运行前手动备份：`cp -r logs/ logs_backup_20260727/`
- 保留最新 20 次运行（`max_runs=20`）+ 7 天内日志
- 添加 `--keep-all-logs` flag 禁用轮转

### 4.2 依赖重建风险

**风险**：venv 重建后包版本飘移导致行为变化。

**预案**：
- 重建前 `pip freeze > requirements_old.txt`
- 重建后 `pip freeze > requirements_new.txt`
- `diff requirements_old.txt requirements_new.txt` 检查差异
- 跑完整测试套件 `pytest tests/` 确认无回归

### 4.3 数据缓存风险

**风险**：增量更新逻辑错误导致特征污染。

**预案**：
- 缓存文件带 hash 校验（symbols + lookback）
- 首次上线强制全量：`--force-rebuild`
- 添加测试对比缓存 vs 全量构建结果 `np.allclose`

---

## 五、成功指标（3 个月后）

| 指标 | 当前 | 目标 | 测量方法 |
|------|------|------|----------|
| **磁盘占用** | 1.6GB | < 1.0GB | `du -sh` 总和 |
| **测试时长** | ~15s | < 8s | `pytest --durations=0` |
| **Demo 启动时间** | ~30s | < 10s | `time python scripts/run_demo_live.py --once` |
| **日志堆积** | 189 子目录 | < 20 个 | `ls logs/agents/ | wc -l` |
| **代码覆盖率** | ~65% | > 75% | `pytest --cov=src` |
| **文档完整度** | 3 个 MD | 8+ 个 MD | docs/ 文件数 |

---

## 六、下一步行动清单

### 立即开始（本周）

- [ ] 运行 `scripts/clean.sh` 清理临时文件
- [ ] 手动归档 `logs/agents/` 旧目录（保留最新 10 个）
- [ ] 合并 `test_robustness_v*.py` 到单文件
- [ ] 添加 `rotate_logs` 到 `MonitorAgent`

### 短期（2 周内）

- [ ] 重建 venv（Python 3.10 纯净环境）
- [ ] 迁移前端到 pnpm
- [ ] 实现数据增量缓存
- [ ] 版本化回测导出

### 中期（1 个月内）

- [ ] 补全架构文档
- [ ] 建立 CI/CD 流水线
- [ ] 性能基准测试套件
- [ ] 贡献指南文档

---

## 附录 A：Makefile 快捷命令

```makefile
.PHONY: clean test lint format install dev

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov/
	find . -name ".DS_Store" -delete

test:
	pytest -q tests/

test-cov:
	pytest --cov=src --cov-report=html --cov-report=term

lint:
	ruff check src/ tests/ scripts/

format:
	ruff format src/ tests/ scripts/

install:
	pip install -e ".[dev]"

dev: install
	python scripts/build_features.py --config configs/default.yaml

rotate-logs:
	python scripts/rotate_logs.py --keep-days 7 --max-runs 20

archive:
	python scripts/archive_logs.py --days 30
```

**使用**：`make clean && make test` 快速验证。

---

## 附录 B：推荐工具链升级

| 当前 | 推荐升级 | 理由 |
|------|----------|------|
| `unittest` | `pytest` ✅ | 已采用 |
| 无 linter | `ruff` ✅ | 已集成 |
| 手动日志 | `loguru` ✅ | 已采用 |
| `npm` | `pnpm` | 磁盘节省 50%+ |
| 无 profiler | `py-spy` | 非侵入性性能分析 |
| 手动版本 | `bumpversion` | 自动化版本管理 |
| 无 changelog | `conventional-commits` | 自动生成 CHANGELOG |

---

## 总结

**核心问题**：日志膨胀 + 临时文件堆积 + 前端依赖重。  
**快速方案**：清理 + 轮转 + pnpm，1 天内见效释放 1GB。  
**长期方向**：插件化 Agent、多交易所支持、模型版本管理。

**优先执行 P0 任务（2.1-2.3）**，3 小时内完成，立即改善系统健康度。
