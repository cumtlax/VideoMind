-- 由 --init-db 在事务中设置目标 schema。仅定义当前结构，不回填旧业务数据。
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS users (
    id UUID PRIMARY KEY,
    -- 内部评测账号不需要网页凭据。
    username TEXT,
    password_hash TEXT,
    external_key TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS users_web_username ON users(username);

CREATE TABLE IF NOT EXISTS conversations (
    id UUID PRIMARY KEY,
    current_video_id UUID,
    memory_version BIGINT NOT NULL DEFAULT 0,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_user_updated
    ON conversations(user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS videos (
    id UUID PRIMARY KEY,
    owner_id UUID REFERENCES users(id),
    source TEXT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('LOCAL', 'ONLINE')),
    title TEXT NOT NULL,
    media_path TEXT,
    duration_ms BIGINT CHECK (duration_ms IS NULL OR duration_ms >= 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS videos_owner_source
    ON videos(owner_id, source) NULLS NOT DISTINCT;

CREATE TABLE IF NOT EXISTS video_tasks (
    id UUID PRIMARY KEY,
    trace_id UUID,
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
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
CREATE INDEX IF NOT EXISTS video_tasks_video_status
    ON video_tasks(video_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS video_tasks_delivery
    ON video_tasks(delivery_state, next_retry_at);

CREATE TABLE IF NOT EXISTS video_parts (
    id UUID PRIMARY KEY,
    task_id UUID NOT NULL REFERENCES video_tasks(id) ON DELETE CASCADE,
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    part_number INTEGER NOT NULL CHECK (part_number >= 0),
    start_ms BIGINT NOT NULL CHECK (start_ms >= 0),
    end_ms BIGINT NOT NULL CHECK (end_ms > start_ms),
    status TEXT NOT NULL CHECK (status IN
        ('PENDING', 'PROCESSING', 'PARTIAL', 'READY', 'FAILED', 'CANCELLED')),
    error_message TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(task_id, part_number)
);
CREATE INDEX IF NOT EXISTS video_parts_video_time
    ON video_parts(video_id, start_ms, end_ms);

CREATE TABLE IF NOT EXISTS video_segments (
    id UUID PRIMARY KEY,
    video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    part_id UUID REFERENCES video_parts(id) ON DELETE SET NULL,
    segment_type TEXT NOT NULL CHECK (segment_type IN
        ('SUBTITLE', 'ASR', 'OCR', 'FRAME_DESCRIPTION', 'VIDEO_METADATA', 'SUMMARY')),
    source_start_ms BIGINT NOT NULL CHECK (source_start_ms >= 0),
    source_end_ms BIGINT NOT NULL CHECK (source_end_ms >= source_start_ms),
    content TEXT NOT NULL,
    frame_path TEXT,
    confidence REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    is_generated BOOLEAN NOT NULL DEFAULT FALSE,
    parent_part_id UUID REFERENCES video_parts(id) ON DELETE SET NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (length(content)>0)
);

-- 长字幕只对摘要建立唯一索引，避免超过 B-tree 单项长度限制。
CREATE OR REPLACE FUNCTION segment_digest(text) RETURNS bytea
    LANGUAGE SQL IMMUTABLE STRICT PARALLEL SAFE SET search_path = pg_catalog
    AS $$ SELECT sha256(convert_to($1, 'UTF8')) $$;
CREATE UNIQUE INDEX IF NOT EXISTS segments_per_part_digest ON video_segments
    (video_id,part_id,segment_type,source_start_ms,source_end_ms,segment_digest(content));
CREATE INDEX IF NOT EXISTS video_segments_video_time
    ON video_segments(video_id, source_start_ms, source_end_ms);
CREATE INDEX IF NOT EXISTS video_segments_type
    ON video_segments(video_id, segment_type);

CREATE TABLE IF NOT EXISTS video_vectors (
    id UUID PRIMARY KEY,
    segment_id UUID NOT NULL REFERENCES video_segments(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    content_hash TEXT NOT NULL,
    embedding public.vector NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(segment_id, model)
);
-- UNIQUE(segment_id, model) 已自带索引。
DROP INDEX IF EXISTS video_vectors_segment_model;

CREATE TABLE IF NOT EXISTS messages (
    id UUID PRIMARY KEY,
    turn_id UUID,
    scope UUID[] NOT NULL DEFAULT ARRAY[]::uuid[],
    corrected_by UUID,
    invalidated BOOLEAN NOT NULL DEFAULT FALSE,
    summary_sources UUID[],
    memory_vector public.vector,
    memory_model TEXT,
    artifacts JSONB NOT NULL DEFAULT '[]'::jsonb,
    request_key TEXT,
    reply_error TEXT,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    video_id UUID REFERENCES videos(id) ON DELETE SET NULL,
    task_id UUID REFERENCES video_tasks(id) ON DELETE SET NULL,
    role TEXT NOT NULL CHECK (role IN ('USER', 'ASSISTANT', 'TOOL', 'SYSTEM')),
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'COMPLETED' CHECK (status IN
        ('WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING', 'COMPLETED', 'FAILED')),
    requested_start_ms BIGINT CHECK (requested_start_ms IS NULL OR requested_start_ms >= 0),
    requested_end_ms BIGINT CHECK
        (requested_end_ms IS NULL OR requested_end_ms >= requested_start_ms),
    required_coverage JSONB NOT NULL DEFAULT '{}'::jsonb,
    evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_scope ON messages(conversation_id,scope,created_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS messages_turn ON messages(conversation_id,turn_id,role)
    WHERE role IN ('USER','ASSISTANT');
CREATE UNIQUE INDEX IF NOT EXISTS pending_request_key ON messages(conversation_id,request_key)
    WHERE request_key IS NOT NULL AND status<>'FAILED';
CREATE INDEX IF NOT EXISTS messages_conversation_time
    ON messages(conversation_id, created_at DESC);
CREATE INDEX IF NOT EXISTS messages_pending
    ON messages(video_id, status, updated_at)
    WHERE status IN ('WAITING_FOR_VIDEO', 'READY_TO_RUN', 'RUNNING');

CREATE TABLE IF NOT EXISTS file_cleanup (
    conversation_id UUID PRIMARY KEY,
    owner_id UUID NOT NULL,
    payload JSONB NOT NULL,
    retry_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 学习产物：算法案例、演示版本与学习笔记。会话删除时级联清理。
CREATE TABLE IF NOT EXISTS algorithm_examples (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    video_id UUID REFERENCES videos(id) ON DELETE SET NULL,
    task_id UUID REFERENCES video_tasks(id) ON DELETE SET NULL,
    algorithm TEXT NOT NULL,
    variant TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'python',
    input_data JSONB NOT NULL DEFAULT '{}'::jsonb,
    code TEXT,
    code_status TEXT NOT NULL DEFAULT 'template',
    field_sources JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS algorithm_examples_conversation
    ON algorithm_examples(conversation_id, created_at DESC);
CREATE INDEX IF NOT EXISTS algorithm_examples_task ON algorithm_examples(task_id);

CREATE TABLE IF NOT EXISTS visualizations (
    visualization_id UUID NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    example_id UUID REFERENCES algorithm_examples(id) ON DELETE SET NULL,
    turn_id UUID,
    artifact_slot TEXT NOT NULL DEFAULT 'demo',
    request_id TEXT NOT NULL,
    base_revision INTEGER CHECK (base_revision IS NULL OR base_revision > 0),
    title TEXT,
    source_label TEXT,
    source_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    spec JSONB NOT NULL,
    engine_version TEXT NOT NULL,
    code JSONB NOT NULL,
    trace JSONB NOT NULL,
    result JSONB,
    total_steps INTEGER NOT NULL CHECK (total_steps >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (visualization_id, revision)
);
-- 首版产物按会话、轮次和插槽唯一；改例修订不争用该槽。
CREATE UNIQUE INDEX IF NOT EXISTS visualizations_first_slot
    ON visualizations(conversation_id, turn_id, artifact_slot)
    WHERE revision = 1 AND turn_id IS NOT NULL;
-- 改例按请求编号幂等。
CREATE UNIQUE INDEX IF NOT EXISTS visualizations_request
    ON visualizations(conversation_id, visualization_id, request_id);
CREATE INDEX IF NOT EXISTS visualizations_conversation
    ON visualizations(conversation_id, created_at DESC);

CREATE TABLE IF NOT EXISTS learning_notes (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_id UUID,
    artifact_slot TEXT NOT NULL DEFAULT 'note',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    references_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    version INTEGER NOT NULL DEFAULT 1 CHECK (version > 0),
    source_label TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS learning_notes_first_slot
    ON learning_notes(conversation_id, turn_id, artifact_slot)
    WHERE turn_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS learning_notes_conversation
    ON learning_notes(conversation_id, created_at DESC);
