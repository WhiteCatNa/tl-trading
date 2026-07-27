# TL Trading - 快捷命令 Makefile

.PHONY: help clean test test-cov test-fast lint format install dev rotate-logs archive health

# 默认目标：显示帮助
help:
	@echo "TL Trading - 可用命令："
	@echo ""
	@echo "  make install       - 安装依赖（开发模式）"
	@echo "  make dev           - 快速开发环境搭建（安装 + 构建特征）"
	@echo ""
	@echo "  make test          - 运行所有测试"
	@echo "  make test-fast     - 快速测试（跳过慢速用例）"
	@echo "  make test-cov      - 测试 + 覆盖率报告"
	@echo ""
	@echo "  make lint          - 代码检查（ruff）"
	@echo "  make format        - 代码格式化（ruff format）"
	@echo ""
	@echo "  make clean         - 清理临时文件（__pycache__ 等）"
	@echo "  make rotate-logs   - 清理旧日志（保留最近 20 次）"
	@echo "  make archive       - 压缩 30 天前的回测结果"
	@echo ""
	@echo "  make health        - 系统健康检查"
	@echo ""

# 清理临时文件
clean:
	@echo "🧹 清理临时文件..."
	@bash scripts/clean.sh

# 运行所有测试
test:
	@echo "🧪 运行测试套件..."
	pytest -q tests/

# 快速测试（跳过 slow 标记的用例）
test-fast:
	@echo "⚡ 快速测试（跳过慢速用例）..."
	pytest -q -m "not slow" tests/

# 测试 + 覆盖率
test-cov:
	@echo "📊 测试 + 覆盖率报告..."
	pytest --cov=src --cov-report=html --cov-report=term tests/
	@echo "HTML 报告: htmlcov/index.html"

# 代码检查
lint:
	@echo "🔍 代码检查（ruff）..."
	ruff check src/ tests/ scripts/

# 代码格式化
format:
	@echo "✨ 代码格式化..."
	ruff format src/ tests/ scripts/

# 安装依赖
install:
	@echo "📦 安装依赖..."
	pip install -U pip setuptools wheel
	pip install -e ".[dev]"

# 开发环境快速搭建
dev: install
	@echo "🚀 构建特征面板..."
	python scripts/build_features.py --config configs/default.yaml
	@echo ""
	@echo "✅ 开发环境就绪！"
	@echo "   运行回测: python scripts/run_system.py --mode backtest --split test"

# 日志轮转
rotate-logs:
	@echo "🔄 清理旧日志..."
	python scripts/rotate_logs.py --keep-days 7 --max-runs 20

# 归档历史回测结果
archive:
	@echo "📦 压缩历史回测结果..."
	python scripts/archive_logs.py --days 30

# 系统健康检查
health:
	@echo "🏥 系统健康检查..."
	@python scripts/run_system.py --mode health
	@echo ""
	@echo "磁盘占用:"
	@du -sh src/ tests/ data/ logs/ .venv/ 2>/dev/null | sort -hr || true
