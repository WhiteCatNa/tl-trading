#!/usr/bin/env python3
"""日志轮转脚本 - 清理旧日志目录并保留最近的运行记录。

Usage:
    python scripts/rotate_logs.py                        # 默认：保留 7 天 + 最新 20 次
    python scripts/rotate_logs.py --keep-days 3          # 保留 3 天
    python scripts/rotate_logs.py --max-runs 10          # 仅保留最新 10 次运行
    python scripts/rotate_logs.py --dry-run              # 预览但不删除
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loguru import logger


def rotate_logs(
    log_dir: Path,
    keep_days: int = 7,
    max_runs: int = 20,
    dry_run: bool = False,
) -> dict[str, int]:
    """轮转日志目录，删除过期的子目录。

    策略：保留「最近 N 天」OR「最新 M 次运行」的日志。

    Args:
        log_dir: 日志根目录（如 logs/agents）
        keep_days: 保留最近 N 天的日志
        max_runs: 保留最新 M 次运行的日志
        dry_run: 预览模式，不实际删除

    Returns:
        统计信息 {"kept": int, "deleted": int, "freed_mb": float}
    """
    if not log_dir.exists():
        logger.warning(f"日志目录不存在: {log_dir}")
        return {"kept": 0, "deleted": 0, "freed_mb": 0.0}

    cutoff_time = datetime.now() - timedelta(days=keep_days)
    subdirs = sorted(log_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)

    kept_count = 0
    deleted_count = 0
    freed_bytes = 0

    logger.info(f"扫描日志目录: {log_dir}")
    logger.info(f"策略: 保留「{keep_days} 天内」OR「最新 {max_runs} 次」")

    for idx, subdir in enumerate(subdirs):
        if not subdir.is_dir():
            continue

        mtime = datetime.fromtimestamp(subdir.stat().st_mtime)
        is_recent = mtime > cutoff_time
        is_top_n = idx < max_runs

        if is_recent or is_top_n:
            kept_count += 1
            reason = "最新" if is_top_n else f"时间 {mtime.date()}"
            logger.debug(f"✓ 保留: {subdir.name} ({reason})")
        else:
            deleted_count += 1
            size = sum(f.stat().st_size for f in subdir.rglob("*") if f.is_file())
            freed_bytes += size

            if dry_run:
                logger.info(f"✗ [DRY-RUN] 将删除: {subdir.name} (~{size / 1024 / 1024:.1f} MB)")
            else:
                logger.info(f"✗ 删除: {subdir.name} (~{size / 1024 / 1024:.1f} MB)")
                shutil.rmtree(subdir, ignore_errors=True)

    freed_mb = freed_bytes / 1024 / 1024
    stats = {"kept": kept_count, "deleted": deleted_count, "freed_mb": freed_mb}

    logger.success(
        f"轮转完成: 保留 {kept_count} 个, 删除 {deleted_count} 个, "
        f"释放 {freed_mb:.1f} MB{' (DRY-RUN)' if dry_run else ''}"
    )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="日志轮转工具")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=ROOT / "logs" / "agents",
        help="日志目录路径 (默认: logs/agents)",
    )
    parser.add_argument(
        "--keep-days",
        type=int,
        default=7,
        help="保留最近 N 天的日志 (默认: 7)",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=20,
        help="保留最新 M 次运行的日志 (默认: 20)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式，不实际删除文件",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TL Trading - 日志轮转工具")
    logger.info("=" * 60)

    # 主日志目录
    stats = rotate_logs(
        log_dir=args.log_dir,
        keep_days=args.keep_days,
        max_runs=args.max_runs,
        dry_run=args.dry_run,
    )

    # 附加清理：audit/release 目录（可选）
    for extra_dir in ["audit", "release", "demo"]:
        extra_path = ROOT / "logs" / extra_dir
        if extra_path.exists():
            extra_stats = rotate_logs(
                log_dir=extra_path,
                keep_days=args.keep_days,
                max_runs=args.max_runs // 2,  # 这些目录保留更少
                dry_run=args.dry_run,
            )
            stats["deleted"] += extra_stats["deleted"]
            stats["freed_mb"] += extra_stats["freed_mb"]

    logger.info("")
    logger.info(f"总计删除 {stats['deleted']} 个目录，释放 {stats['freed_mb']:.1f} MB")

    if args.dry_run:
        logger.warning("⚠️  这是预览模式，未实际删除文件。")
        logger.info("移除 --dry-run 参数以执行真实删除。")


if __name__ == "__main__":
    main()
