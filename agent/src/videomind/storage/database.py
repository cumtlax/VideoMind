"""共享 PostgreSQL 连接池和事务化建表。"""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from videomind.config import database_dsn

_current = ContextVar("videomind_dsn", default=None)
_pools = {}
_lock = Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS session_videos (
    id BIGSERIAL PRIMARY KEY, session TEXT NOT NULL, source TEXT NOT NULL,
    subtitle TEXT, title TEXT NOT NULL, touched TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    UNIQUE(session, source)
);
CREATE TABLE IF NOT EXISTS turns (
    id BIGSERIAL PRIMARY KEY, media TEXT, session TEXT, question TEXT, answer TEXT
);
ALTER TABLE turns ADD COLUMN IF NOT EXISTS disputed_by BIGINT;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ;
ALTER TABLE turns ALTER COLUMN created_at SET DEFAULT now();
ALTER TABLE turns ADD COLUMN IF NOT EXISTS importance SMALLINT NOT NULL DEFAULT 1;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS topic TEXT;
CREATE INDEX IF NOT EXISTS by_session ON turns(media, session, id);
CREATE TABLE IF NOT EXISTS notes (
    media TEXT, session TEXT, note TEXT, PRIMARY KEY(media, session)
);
CREATE TABLE IF NOT EXISTS profiles (
    session TEXT PRIMARY KEY, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pending (
    media TEXT, session TEXT, job TEXT, state TEXT,
    PRIMARY KEY(media,session,job)
);
CREATE TABLE IF NOT EXISTS study (
    media TEXT, session TEXT, field TEXT, data TEXT,
    PRIMARY KEY(media, session, field)
);
CREATE TABLE IF NOT EXISTS extracts (
    turn BIGINT PRIMARY KEY, media TEXT, session TEXT, question TEXT, answer TEXT
);
ALTER TABLE extracts ADD COLUMN IF NOT EXISTS full_index BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS extract_scope ON extracts(media,session,turn);
CREATE TABLE IF NOT EXISTS extract_terms (
    media TEXT, session TEXT, term TEXT, turn BIGINT,
    PRIMARY KEY(media,session,term,turn)
);
CREATE TABLE IF NOT EXISTS memory_vectors (
    turn BIGINT REFERENCES extracts(turn) ON DELETE CASCADE,
    model TEXT NOT NULL, embedding public.vector NOT NULL,
    PRIMARY KEY(turn, model)
);
CREATE TABLE IF NOT EXISTS memory_passages (
    turn BIGINT REFERENCES extracts(turn) ON DELETE CASCADE,
    model TEXT NOT NULL, ordinal INTEGER NOT NULL,
    body TEXT NOT NULL, embedding public.vector NOT NULL,
    PRIMARY KEY(turn,model,ordinal)
);
CREATE TABLE IF NOT EXISTS videos (
    media TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
    duration DOUBLE PRECISION NOT NULL, parts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS transcript_parts (
    media TEXT REFERENCES videos ON DELETE CASCADE,
    part INTEGER, PRIMARY KEY(media, part)
);
CREATE TABLE IF NOT EXISTS subtitles (
    media TEXT, part INTEGER, ordinal INTEGER, cue TEXT NOT NULL,
    start_sec DOUBLE PRECISION NOT NULL, end_sec DOUBLE PRECISION NOT NULL,
    body TEXT NOT NULL, PRIMARY KEY(media, part, ordinal),
    FOREIGN KEY(media, part) REFERENCES transcript_parts ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS subtitle_time ON subtitles(media, start_sec);
CREATE TABLE IF NOT EXISTS subtitle_vectors (
    key TEXT PRIMARY KEY, embedding public.vector NOT NULL
);
"""


@contextmanager
def use_database(dsn):
    token = _current.set(dsn)
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def database_errors():
    try:
        yield
    except psycopg.Error as exc:
        raise ValueError(f"PostgreSQL 操作失败（{exc.sqlstate or type(exc).__name__}），"
                         "请检查连接、vector 扩展和 videomind 模式权限。") from None


def configure(conn):
    conn.execute("SET search_path TO videomind, public")
    register_vector(conn)


def pool():
    dsn = _current.get() or database_dsn()
    if not dsn:
        raise ValueError("请在 .env 中设置 VIDEOMIND_POSTGRES_DSN")
    with _lock, database_errors():
        if dsn not in _pools:
            # 先同步检查扩展，避免连接池在错误配置下反复重试。
            with psycopg.connect(dsn, connect_timeout=6) as conn:
                conn.execute("SELECT pg_advisory_xact_lock(15770015)")
                if not conn.execute("SELECT to_regtype('public.vector')").fetchone()[0]:
                    raise ValueError("请在目标数据库执行 CREATE EXTENSION vector WITH SCHEMA public")
                if not conn.execute("SELECT to_regnamespace('videomind')").fetchone()[0]:
                    conn.execute("CREATE SCHEMA videomind")
                conn.execute("SET LOCAL search_path TO videomind, public")
                conn.execute(SCHEMA)
            instance = ConnectionPool(
                dsn, min_size=1, max_size=12, timeout=8, open=True,
                kwargs={"autocommit": True, "connect_timeout": 6},
                configure=configure, check=ConnectionPool.check_connection)
            atexit.register(instance.close)
            _pools[dsn] = instance
        return _pools[dsn]


@contextmanager
def connection():
    with database_errors(), pool().connection() as conn:
        yield conn
