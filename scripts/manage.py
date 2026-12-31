"""数据库和缓存维护。所有清理默认只预览。"""

import argparse
import sys
from uuid import UUID

import psycopg
from videomind.config import load_environment
from videomind.storage import asr, cache
from videomind.storage.database import initialize
from videomind.storage.repositories import TaskRepository, VideoRepository
from videomind.workflow.index import IndexService


def cache_report(video_id=None, *, expired=False, clean=False, apply=False):
    keys = None
    if video_id:
        video = VideoRepository().get(video_id)
        if not video:
            raise ValueError("找不到指定的视频")
        keys = cache.keys_for(video_id, video.source, video.source_type)
    protected = TaskRepository().active_cache_keys() if clean else set()
    return cache.report(
        keys, expired=expired, clean=clean, apply=apply, protected=protected
    )


def run(argv=None):
    parser = argparse.ArgumentParser(description="VideoMind 数据库和缓存维护")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--init-db", action="store_true", help="初始化或升级数据库")
    actions.add_argument("--reindex", action="store_true", help="补建向量索引")
    actions.add_argument(
        "--cache", choices=("stats", "migrate", "index-asr", "expired", "clean")
    )
    parser.add_argument("--video-id", type=UUID, help="指定视频 UUID")
    parser.add_argument(
        "--apply", action="store_true", help="执行缓存清理，省略时仅预览"
    )
    args = parser.parse_args(argv)
    clean = args.cache in ("expired", "clean")
    if args.cache == "clean" and not args.video_id:
        parser.error("按视频清理必须指定 --video-id")
    if args.video_id and args.cache not in ("clean", "stats"):
        parser.error("--video-id 仅用于 --cache clean 或 stats")
    if args.apply and not clean:
        parser.error("--apply 仅用于 --cache clean 或 expired")
    load_environment()
    try:
        if args.init_db:
            print("已初始化", initialize())
        elif args.reindex:
            print("新增或更新向量", IndexService().backfill())
        elif args.cache == "index-asr":
            print("已索引 ASR 缓存文件", asr.rebuild_index())
        elif args.cache == "migrate":
            print("迁移的目录或文件数", cache.migrate())
        else:
            print(
                cache_report(
                    args.video_id,
                    expired=args.cache == "expired",
                    clean=clean,
                    apply=args.apply,
                )
            )
            if not clean and not args.video_id:
                print(asr.report())
    except psycopg.Error:
        sys.exit("无法连接或初始化 PostgreSQL，请检查 .env 和 pgvector。")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    run()
