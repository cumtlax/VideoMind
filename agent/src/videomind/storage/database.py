"""VideoMind 的独立 PostgreSQL + pgvector 存储边界。"""

from __future__ import annotations

import atexit
import os
import re
import sysconfig
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from threading import Lock

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg_pool import ConnectionPool

from videomind.config import database_dsn

# 调用方统一使用 video_tasks 的别名 t。暂停时冻结展示值。
PARSE_MS_SQL = """CASE
    WHEN t.started_at IS NULL THEN NULL
    WHEN t.finished_at IS NOT NULL THEN round(extract(epoch FROM (t.finished_at-t.started_at))*1000)::bigint
    WHEN t.status='PAUSED' THEN round(extract(epoch FROM (t.updated_at-t.started_at))*1000)::bigint
    ELSE NULL END AS parse_ms"""

DEFAULT_SCHEMA = "videomind_v24"
_SCHEMA_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_current_dsn: ContextVar[str | None] = ContextVar("videomind_dsn", default=None)
_pools: dict[tuple[str, str], ConnectionPool] = {}
_lock = Lock()


def schema_name() -> str:
    """返回并校验 schema 名称，避免动态 SQL 注入。"""

    value = os.getenv("VIDEOMIND_SCHEMA", DEFAULT_SCHEMA).strip()
    if value.lower() in {"videomind", "public", "information_schema"} or value.lower().startswith("pg_"):
        raise ValueError("请使用独立的 schema")
    if not _SCHEMA_PATTERN.fullmatch(value):
        raise ValueError("VIDEOMIND_SCHEMA 只能包含字母、数字和下划线，且必须以字母或下划线开头")
    return value


def _dsn() -> str:
    value = _current_dsn.get() or database_dsn()
    if not value or not value.strip():
        raise ValueError("请在 .env 中设置 VIDEOMIND_POSTGRES_DSN")
    return value


@contextmanager
def use_database(dsn: str):
    token = _current_dsn.set(dsn)
    try:
        yield
    finally:
        _current_dsn.reset(token)


def _configure(conn, *, schema):
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
    register_vector(conn)


def pool() -> ConnectionPool:
    """获取按数据库与 schema 隔离的连接池。"""

    dsn = _dsn()
    key = (dsn, schema_name())
    with _lock:
        if key not in _pools:
            instance = ConnectionPool(
                dsn,
                min_size=1,
                max_size=8,
                timeout=8,
                open=True,
                kwargs={"autocommit": True, "connect_timeout": 6},
                configure=partial(_configure, schema=key[1]),
                check=ConnectionPool.check_connection,
            )
            atexit.register(instance.close)
            _pools[key] = instance
        return _pools[key]


class DatabaseError(ValueError):
    """保留 SQLSTATE 供 Worker 分类，避免把 SQL 参数写入任务和日志。"""

    def __init__(self, exc):
        self.sqlstate = exc.sqlstate
        super().__init__(f"PostgreSQL 操作失败（{self.sqlstate or type(exc).__name__}）")


@contextmanager
def connection():
    """提供已设置 search_path 的连接。"""

    try:
        with pool().connection() as conn:
            yield conn
    except psycopg.Error as exc:
        raise DatabaseError(exc) from None


@contextmanager
def worker_connection():
    with psycopg.connect(_dsn(), autocommit=True, connect_timeout=6) as db:
        db.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema_name())))
        yield db


def coordinator_online():
    with connection() as db:
        return db.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_locks
                WHERE database=(SELECT oid FROM pg_database WHERE datname=current_database())
                AND locktype='advisory' AND granted AND classid=0 AND objid=240003 AND objsubid=1
            )""").fetchone()[0]


def schema_file() -> Path:
    """源码开发与安装包共用 database/init.sql。"""
    source = Path(__file__).resolve().parents[4] / "database" / "init.sql"
    if source.is_file():
        return source
    return Path(sysconfig.get_path("data")) / "share" / "videomind" / "database" / "init.sql"


def migrations_dir() -> Path:
    source = Path(__file__).resolve().parents[4] / "database" / "migrations"
    if source.is_dir():
        return source
    return Path(sysconfig.get_path("data")) / "share" / "videomind" / "database" / "migrations"


# 分段解析版本的库：需要先执行 20270102 迁移再套用当前 init.sql。
_LEGACY_PIPELINE_SQL = """
SELECT (
    (to_regclass('video_segments') IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema=current_schema() AND table_name='video_segments' AND column_name='task_id'))
    OR to_regclass('video_parts') IS NOT NULL
    OR to_regclass('algorithm_examples') IS NOT NULL
    OR EXISTS (SELECT 1 FROM information_schema.columns
        WHERE table_schema=current_schema() AND table_name='messages' AND column_name='required_coverage')
    OR EXISTS (SELECT 1 FROM information_schema.columns
        WHERE table_schema=current_schema() AND table_name='messages' AND column_name='corrected_by')
)
"""


def initialize() -> str:
    """在独立事务中初始化或升级当前结构，重复执行保留已有数据。"""
    schema = schema_name()
    ddl = schema_file().read_text(encoding="utf-8")
    with psycopg.connect(_dsn(), connect_timeout=6) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(240001)")
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        # 不回退到 public，避免清理同名索引或引用其他应用的表。
        conn.execute(sql.SQL("SET LOCAL search_path TO {}").format(sql.Identifier(schema)))
        if conn.execute(_LEGACY_PIPELINE_SQL).fetchone()[0]:
            conn.execute((migrations_dir() / "20270102_single_pass_pipeline.sql").read_text(encoding="utf-8"))
        if conn.execute("""SELECT 1 FROM information_schema.columns WHERE table_schema=current_schema()
                           AND table_name='visualizations' AND column_name='revision'""").fetchone():
            conn.execute((migrations_dir() / "20270103_original_visualization.sql").read_text(encoding="utf-8"))
        conn.execute(ddl)
    return schema
