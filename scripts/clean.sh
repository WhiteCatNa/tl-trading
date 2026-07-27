#!/bin/bash
# TL Trading - 系统清理脚本
# 清理 Python 临时文件、测试缓存、macOS 垃圾文件

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

echo "🧹 开始清理 TL Trading 项目..."

# 清理 Python 编译缓存
echo "  → 清理 __pycache__ ..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
echo "  → 清理 .pyc/.pyo 文件..."
find . -type f -name "*.pyc" -delete 2>/dev/null || true
find . -type f -name "*.pyo" -delete 2>/dev/null || true

# 清理测试缓存
echo "  → 清理 pytest 缓存..."
rm -rf .pytest_cache

# 清理 Ruff 缓存
echo "  → 清理 ruff 缓存..."
rm -rf .ruff_cache

# 清理覆盖率报告
echo "  → 清理覆盖率报告..."
rm -rf .coverage htmlcov/

# 清理 macOS 垃圾
echo "  → 清理 .DS_Store 文件..."
find . -name ".DS_Store" -delete 2>/dev/null || true

# 清理前端构建产物（可选）
if [ -d "tl-desk-ui/dist" ]; then
    echo "  → 清理前端构建产物..."
    rm -rf tl-desk-ui/dist
fi

# 清理前端 parcel 缓存
if [ -d "tl-desk-ui/.parcel-cache" ]; then
    echo "  → 清理 Parcel 缓存..."
    rm -rf tl-desk-ui/.parcel-cache
fi

echo ""
echo "✅ 清理完成！"
echo ""

# 显示清理后的磁盘占用
echo "📊 当前磁盘占用："
du -sh src/ tests/ scripts/ data/ logs/ tl-desk-ui/ .venv/ .git/ 2>/dev/null | sort -hr

echo ""
echo "💡 提示："
echo "  - 如需清理旧日志: python scripts/rotate_logs.py"
echo "  - 如需重建虚拟环境: rm -rf .venv && python3 -m venv .venv"
echo "  - 如需压缩历史回测: python scripts/archive_logs.py"
