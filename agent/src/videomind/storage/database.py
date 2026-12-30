"""VideoMind 的独立 PostgreSQL + pgvector 存储边界。"""

from __future__ import annotations

import atexit
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from threading import Lock

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg_pool import ConnectionPool

from videomind.config import database_dsn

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


@contextmanager
def worker_lock():
    # 独立会话持锁，退出或连接断开后 PostgreSQL 自动释放。
    with worker_connection() as db:
        if not db.execute("SELECT pg_try_advisory_lock(240003)").fetchone()[0]:
            raise ValueError("已有 VideoMind Worker 正在运行")
        yield db


def coordinator_online():
    with connection() as db:
        return db.execute("""
            SELECT EXISTS (
                SELECT 1 FROM pg_locks
                WHERE database=(SELECT oid FROM pg_database WHERE datname=current_database())
                AND locktype='advisory' AND granted AND classid=0 AND objid=240003 AND objsubid=1
            )""").fetchone()[0]


def _qualified(schema: str, table: str):
    return sql.SQL("{}.{}").format(sql.Identifier(schema), sql.Identifier(table))


def _cleanup_sql(schema):
    return sql.SQL("""
        CREATE TABLE IF NOT EXISTS {} (
            conversation_id UUID PRIMARY KEY,
            owner_id UUID NOT NULL,
            payload JSONB NOT NULL,
            retry_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """).format(_qualified(schema, "file_cleanup"))


def upgrade_worker_index(db):
    """仅在新 Worker 已持有独占锁时升级旧索引，不打断正在消费的旧进程。"""
    schema = schema_name()
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(240001)")
        db.execute(_cleanup_sql(schema))
        old = _qualified(schema, "segments_per_part").as_string(db)
        if db.execute("SELECT to_regclass(%s)", (old,)).fetchone()[0]:
            db.execute(_segment_index_sql(schema))


def _segment_index_sql(schema):
    return sql.SQL("""
        CREATE OR REPLACE FUNCTION {segment_digest}(text) RETURNS bytea
            LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog
            AS $$ SELECT sha256(convert_to($1, 'UTF8')) $$;
        CREATE UNIQUE INDEX IF NOT EXISTS segments_per_part_digest ON {video_segments}
            (video_id,part_id,segment_type,source_start_ms,source_end_ms,{segment_digest}(content));
        DROP INDEX IF EXISTS {legacy_index};
    """).format(
        segment_digest=_qualified(schema, "segment_digest"),
        video_segments=_qualified(schema, "video_segments"),
        legacy_index=_qualified(schema, "segments_per_part"),
    )


def initialize() -> str:
    """初始化 schema 和八张核心表，返回 schema 名称。

    初始化是幂等的，创建缺失对象并升级索引。不会删除旧表，也不会清空已有记录。
    """

    schema = schema_name()
    dsn = _dsn()
    with psycopg.connect(dsn, connect_timeout=6) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(240001)")
        vector_type = conn.execute("SELECT 1 WHERE to_regtype('public.vector') IS NOT NULL").fetchone()
        if not vector_type:
            raise ValueError("目标 PostgreSQL 未启用 pgvector，请先安装并执行 CREATE EXTENSION vector")
        conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"))
        old = _qualified(schema, "segments_per_part").as_string(conn)
        legacy = conn.execute("SELECT to_regclass(%s)", (old,)).fetchone()[0]
        if legacy and not conn.execute("SELECT pg_try_advisory_xact_lock(240003)").fetchone()[0]:
            raise ValueError("请先停止旧 Worker，再升级视频索引。")
        conn.execute(_schema_sql(schema))
        # 保留历史向量，允许不同模型维度。读写时按 memory_model 隔离。
        if conn.execute("""SELECT 1 FROM pg_attribute WHERE attrelid='messages'::regclass
                           AND attname='memory_vector' AND atttypmod >= 0""").fetchone():
            conn.execute("ALTER TABLE messages ALTER COLUMN memory_vector TYPE public.vector")
        conn.execute(_cleanup_sql(schema))
    return schema


def _schema_sql(schema: str):
    """返回建表语句。schema 已经过校验，表名全部使用固定标识符。"""

    return sql.SQL(
        """
        CREATE TABLE IF NOT EXISTS {users} (
            id UUID PRIMARY KEY,
            external_key TEXT NOT NULL UNIQUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );

        -- CLI 与评测账户没有 Web 凭据，不能通过登录接口认领。
        ALTER TABLE {users}
            ADD COLUMN IF NOT EXISTS username TEXT,
            ADD COLUMN IF NOT EXISTS password_hash TEXT;
        CREATE UNIQUE INDEX IF NOT EXISTS users_web_username ON {users}(username);

        CREATE TABLE IF NOT EXISTS {conversations} (
            id UUID PRIMARY KEY,
            user_id UUID NOT NULL REFERENCES {users}(id) ON DELETE CASCADE,
            title TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        ALTER TABLE {conversations} ADD COLUMN IF NOT EXISTS current_video_id UUID;
        CREATE INDEX IF NOT EXISTS conversations_user_updated
            ON {conversations}(user_id, updated_at DESC);

        CREATE TABLE IF NOT EXISTS {videos} (
            id UUID PRIMARY KEY,
            source TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN ('LOCAL', 'ONLINE')),
            title TEXT NOT NULL,
            media_path TEXT,
            duration_ms BIGINT CHECK (duration_ms IS NULL OR duration_ms >= 0),
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        -- 非 Web 来源沿用旧的共享空间。替换索引和建表在同一事务内完成。
        ALTER TABLE {videos} ADD COLUMN IF NOT EXISTS owner_id UUID REFERENCES {users}(id);
        CREATE UNIQUE INDEX IF NOT EXISTS videos_owner_source
            ON {videos}(owner_id, source) NULLS NOT DISTINCT;
        ALTER TABLE {videos} DROP CONSTRAINT IF EXISTS videos_source_key;

        CREATE TABLE IF NOT EXISTS {video_tasks} (
            id UUID PRIMARY KEY,
            video_id UUID NOT NULL REFERENCES {videos}(id) ON DELETE CASCADE,
            conversation_id UUID REFERENCES {conversations}(id) ON DELETE SET NULL,
            status TEXT NOT NULL CHECK (status IN
                ('PENDING', 'PROCESSING', 'PARTIAL', 'RETRYING', 'PAUSED', 'READY', 'FAILED', 'CANCELLED')),
            current_stage TEXT,
            target_start_ms BIGINT CHECK (target_start_ms IS NULL OR target_start_ms >= 0),
            target_end_ms BIGINT CHECK (target_end_ms IS NULL OR target_end_ms >= target_start_ms),
            config_fingerprint TEXT NOT NULL,
            total_parts INTEGER NOT NULL DEFAULT 0 CHECK (total_parts >= 0),
            completed_parts INTEGER NOT NULL DEFAULT 0 CHECK (completed_parts >= 0),
            generation INTEGER NOT NULL DEFAULT 1 CHECK (generation > 0),
            delivery_state TEXT NOT NULL DEFAULT 'PENDING',
            next_retry_at TIMESTAMPTZ,
            error_message TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            started_at TIMESTAMPTZ,
            finished_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        ALTER TABLE {video_tasks} ADD COLUMN IF NOT EXISTS trace_id UUID;
        ALTER TABLE {video_tasks} DROP CONSTRAINT IF EXISTS video_tasks_status_check;
        ALTER TABLE {video_tasks} ADD CONSTRAINT video_tasks_status_check CHECK (status IN
            ('PENDING', 'PROCESSING', 'PARTIAL', 'RETRYING', 'PAUSED', 'READY', 'FAILED', 'CANCELLED'));
        CREATE INDEX IF NOT EXISTS video_tasks_video_status
            ON {video_tasks}(video_id, status, updated_at DESC);
        CREATE INDEX IF NOT EXISTS video_tasks_delivery
            ON {video_tasks}(delivery_state, next_retry_at);

        CREATE TABLE IF NOT EXISTS {video_parts} (
            id UUID PRIMARY KEY,
            task_id UUID NOT NULL REFERENCES {video_tasks}(id) ON DELETE CASCADE,
            video_id UUID NOT NULL REFERENCES {videos}(id) ON DELETE CASCADE,
            part_number INTEGER NOT NULL CHECK (part_number >= 0),
            start_ms BIGINT NOT NULL CHECK (start_ms >= 0),
            end_ms BIGINT NOT NULL CHECK (end_ms > start_ms),
            status TEXT NOT NULL CHECK (status IN
                ('PENDING', 'PROCESSING', 'PARTIAL', 'READY', 'FAILED', 'CANCELLED')),
            error_message TEXT,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(task_id, part_number)
        );
        CREATE INDEX IF NOT EXISTS video_parts_video_time
            ON {video_parts}(video_id, start_ms, end_ms);

        CREATE TABLE IF NOT EXISTS {video_segments} (
            id UUID PRIMARY KEY,
            video_id UUID NOT NULL REFERENCES {videos}(id) ON DELETE CASCADE,
            part_id UUID REFERENCES {video_parts}(id) ON DELETE SET NULL,
            segment_type TEXT NOT NULL,
            source_start_ms BIGINT NOT NULL CHECK (source_start_ms >= 0),
            source_end_ms BIGINT NOT NULL CHECK (source_end_ms >= source_start_ms),
            content TEXT NOT NULL,
            frame_path TEXT,
            confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
            is_generated BOOLEAN NOT NULL DEFAULT FALSE,
            parent_part_id UUID REFERENCES {video_parts}(id) ON DELETE SET NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CHECK (length(content)>0)
        );
        ALTER TABLE {video_segments} DROP CONSTRAINT IF EXISTS
            video_segments_video_id_segment_type_source_start_ms_source_key;
        {segment_index}
        ALTER TABLE {video_segments} DROP CONSTRAINT IF EXISTS video_segments_segment_type_check;
        ALTER TABLE {video_segments} ADD CONSTRAINT video_segments_segment_type_check
            CHECK (segment_type IN ('SUBTITLE','ASR','OCR','FRAME_DESCRIPTION','VIDEO_METADATA','SUMMARY'));
        UPDATE {video_segments} SET segment_type='SUBTITLE'
            WHERE segment_type='ASR' AND metadata->>'origin'='SUBTITLE';
        CREATE INDEX IF NOT EXISTS video_segments_video_time
            ON {video_segments}(video_id, source_start_ms, source_end_ms);
        CREATE INDEX IF NOT EXISTS video_segments_type
            ON {video_segments}(video_id, segment_type);

        CREATE TABLE IF NOT EXISTS {video_vectors} (
            id UUID PRIMARY KEY,
            segment_id UUID NOT NULL REFERENCES {video_segments}(id) ON DELETE CASCADE,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL CHECK (dimensions > 0),
            content_hash TEXT NOT NULL,
            embedding public.vector NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE(segment_id, model)
        );
        CREATE INDEX IF NOT EXISTS video_vectors_segment_model
            ON {video_vectors}(segment_id, model);

        CREATE TABLE IF NOT EXISTS {messages} (
            id UUID PRIMARY KEY,
            conversation_id UUID NOT NULL REFERENCES {conversations}(id) ON DELETE CASCADE,
            video_id UUID REFERENCES {videos}(id) ON DELETE SET NULL,
            task_id UUID REFERENCES {video_tasks}(id) ON DELETE SET NULL,
            role TEXT NOT NULL CHECK (role IN ('USER', 'ASSISTANT', 'TOOL', 'SYSTEM')),
            content TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'COMPLETED' CHECK (status IN
                ('WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING', 'COMPLETED', 'FAILED')),
            requested_start_ms BIGINT CHECK (requested_start_ms IS NULL OR requested_start_ms >= 0),
            requested_end_ms BIGINT CHECK
                (requested_end_ms IS NULL OR requested_end_ms >= requested_start_ms),
            required_coverage JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        ALTER TABLE {conversations} ADD COLUMN IF NOT EXISTS memory_version BIGINT NOT NULL DEFAULT 0;
        ALTER TABLE {messages}
            ADD COLUMN IF NOT EXISTS turn_id UUID,
            ADD COLUMN IF NOT EXISTS scope UUID[] NOT NULL DEFAULT ARRAY[]::uuid[],
            ADD COLUMN IF NOT EXISTS corrected_by UUID,
            ADD COLUMN IF NOT EXISTS invalidated BOOLEAN NOT NULL DEFAULT FALSE,
            ADD COLUMN IF NOT EXISTS summary_sources UUID[],
            ADD COLUMN IF NOT EXISTS memory_vector public.vector,
            ADD COLUMN IF NOT EXISTS memory_model TEXT,
            ADD COLUMN IF NOT EXISTS artifacts JSONB NOT NULL DEFAULT '[]'::jsonb;
        -- 为早期版本已完整保存的连续问答建立关联，跳过未完成请求。
        WITH ordered AS (
            SELECT id, role, lag(id) OVER w AS prev,lag(role) OVER w AS prev_role,video_id,evidence
            FROM {messages} WHERE status='COMPLETED' AND turn_id IS NULL AND role IN ('USER','ASSISTANT')
            WINDOW w AS (PARTITION BY conversation_id ORDER BY created_at,id)
        ), pairs AS (
            SELECT id,prev,ARRAY(SELECT DISTINCT x FROM (
                SELECT (r->>'video_id')::uuid AS x FROM jsonb_array_elements(evidence) r
                WHERE r->>'video_id' ~ '^[0-9a-fA-F-]{{36}}$'
                UNION ALL SELECT video_id WHERE video_id IS NOT NULL
            ) ids ORDER BY x) AS scope FROM ordered WHERE role='ASSISTANT' AND prev_role='USER'
        )
        UPDATE {messages} m SET turn_id=p.prev,scope=p.scope FROM pairs p WHERE m.id IN (p.id,p.prev);
        CREATE INDEX IF NOT EXISTS messages_scope ON {messages}(conversation_id,scope,created_at DESC);
        CREATE UNIQUE INDEX IF NOT EXISTS messages_turn ON {messages}(conversation_id,turn_id,role)
            WHERE role IN ('USER','ASSISTANT');
        ALTER TABLE {messages}
            ADD COLUMN IF NOT EXISTS request_key TEXT,
            ADD COLUMN IF NOT EXISTS reply_error TEXT,
            ADD COLUMN IF NOT EXISTS notified_at TIMESTAMPTZ;
        CREATE UNIQUE INDEX IF NOT EXISTS pending_request_key ON {messages}(conversation_id,request_key)
            WHERE request_key IS NOT NULL AND status<>'FAILED';
        CREATE INDEX IF NOT EXISTS messages_conversation_time
            ON {messages}(conversation_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS messages_pending
            ON {messages}(video_id, status, updated_at)
            WHERE status IN ('WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING');
        """
    ).format(
        users=_qualified(schema, "users"),
        conversations=_qualified(schema, "conversations"),
        videos=_qualified(schema, "videos"),
        video_tasks=_qualified(schema, "video_tasks"),
        video_parts=_qualified(schema, "video_parts"),
        video_segments=_qualified(schema, "video_segments"),
        segment_index=_segment_index_sql(schema),
        video_vectors=_qualified(schema, "video_vectors"),
        messages=_qualified(schema, "messages"),
    )


__all__ = ["connection", "initialize", "schema_name", "use_database"]
