#!/usr/bin/env python3
"""历史日志归档脚本 - 压缩旧的 JSON/CSV 回测结果。

Usage:
    python scripts/archive_logs.py                    # 默认压缩 30 天前的文件
    python scripts/archive_logs.py --days 60          # 压缩 60 天前的文件
    python scripts/archive_logs.py --dry-run          # 预览模式
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loguru import logger


def archive_old_files(
    log_dir: Path,
    days: int = 30,
    extensions: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """压缩旧的日志文件为 .gz 格式。

    Args:
        log_dir: 日志目录
        days: 压缩 N 天前的文件
        extensions: 文件扩展名列表（默认: [".json", ".csv"]）
        dry_run: 预览模式

    Returns:
        统计信息 {"archived": int, "saved_mb": float}
    """
    if not log_dir.exists():
        logger.warning(f"目录不存在: {log_dir}")
        return {"archived": 0, "saved_mb": 0.0}

    extensions = extensions or [".json", ".csv"]
    cutoff_time = datetime.now() - timedelta(days=days)

    archived_count = 0
    saved_bytes = 0

    logger.info(f"扫描目录: {log_dir}")
    logger.info(f"压缩 {days} 天前的文件（扩展名: {', '.join(extensions)}）")

    for ext in extensions:
        for file_path in log_dir.rglob(f"*{ext}"):
            if file_path.suffix == ".gz":
                continue  # 跳过已压缩文件

            mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
            if mtime < cutoff_time:
                original_size = file_path.stat().st_size
                gz_path = file_path.with_suffix(file_path.suffix + ".gz")

                if dry_run:
                    logger.info(f"📦 [DRY-RUN] 将压缩: {file_path.relative_to(ROOT)}")
                else:
                    try:
                        with open(file_path, "rb") as f_in:
                            with gzip.open(gz_path, "wb", compresslevel=9) as f_out:
                                shutil.copyfileobj(f_in, f_out)

                        compressed_size = gz_path.stat().st_size
                        saved = original_size - compressed_size
                        saved_bytes += saved

                        file_path.unlink()  # 删除原始文件
                        archived_count += 1

                        logger.info(
                            f"📦 压缩: {file_path.name} → {gz_path.name} "
                            f"(节省 {saved / 1024:.1f} KB)"
                        )
                    except Exception as e:
                        logger.error(f"压缩失败 {file_path.name}: {e}")

    saved_mb = saved_bytes / 1024 / 1024
    stats = {"archived": archived_count, "saved_mb": saved_mb}

    logger.success(
        f"归档完成: 压缩 {archived_count} 个文件, "
        f"节省 {saved_mb:.1f} MB{' (DRY-RUN)' if dry_run else ''}"
    )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="历史日志归档工具")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=ROOT / "logs",
        help="日志根目录 (默认: logs/)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=30,
        help="压缩 N 天前的文件 (默认: 30)",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".json", ".csv"],
        help="文件扩展名 (默认: .json .csv)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式，不实际压缩",
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("TL Trading - 历史日志归档工具")
    logger.info("=" * 60)

    total_stats = {"archived": 0, "saved_mb": 0.0}

    # 归档主日志目录及子目录
    for subdir in args.log_dir.iterdir():
        if subdir.is_dir():
            stats = archive_old_files(
                log_dir=subdir,
                days=args.days,
                extensions=args.extensions,
                dry_run=args.dry_run,
            )
            total_stats["archived"] += stats["archived"]
            total_stats["saved_mb"] += stats["saved_mb"]

    logger.info("")
    logger.info(
        f"总计压缩 {total_stats['archived']} 个文件，"
        f"节省 {total_stats['saved_mb']:.1f} MB"
    )

    if args.dry_run:
        logger.warning("⚠️  这是预览模式，未实际压缩文件。")
        logger.info("移除 --dry-run 参数以执行真实压缩。")


if __name__ == "__main__":
    main()
