-- 增量迁移（2027-01-01）：学习产物三表。
-- 用法：在目标 schema 内执行（psql -v ON_ERROR_STOP=1 -f database/migrations/20270101_learning_artifacts.sql），
-- 或直接运行 `uv run --locked python -m scripts.manage --init-db`（init.sql 全部 IF NOT EXISTS，重复执行安全）。
-- 回退：只关闭学习产物写入（保留新增表与既有数据），不删除表、不 DROP。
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
