-- 增量迁移（2027-01-02）：整片解析，移除分段表、分区等待与旧算法案例表。
-- 用法：由 initialize() 检测到分段版本旧库时自动执行（在独立事务内），
-- 也可以在目标 schema 内用 psql -1 -v ON_ERROR_STOP=1 -f 本文件手动执行；重复执行安全。

-- 1. 片段归属改为任务，不再经过 video_parts。
ALTER TABLE video_segments ADD COLUMN IF NOT EXISTS task_id UUID REFERENCES video_tasks(id) ON DELETE CASCADE;
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = current_schema() AND table_name = 'video_segments' AND column_name = 'part_id')
       AND to_regclass('video_parts') IS NOT NULL THEN
        EXECUTE 'UPDATE video_segments s SET task_id = p.task_id FROM video_parts p WHERE s.part_id = p.id AND s.task_id IS NULL';
    END IF;
END $$;
DELETE FROM video_segments WHERE task_id IS NULL;
ALTER TABLE video_segments ALTER COLUMN task_id SET NOT NULL;
DROP INDEX IF EXISTS segments_per_part_digest;
ALTER TABLE video_segments DROP COLUMN IF EXISTS part_id;
ALTER TABLE video_segments DROP COLUMN IF EXISTS parent_part_id;
DROP TABLE IF EXISTS video_parts;
CREATE UNIQUE INDEX IF NOT EXISTS segments_task_digest ON video_segments
    (video_id,task_id,segment_type,source_start_ms,source_end_ms,segment_digest(content));

-- 2. 任务不再分段，去掉分段计数和未使用的目标范围。
ALTER TABLE video_tasks DROP COLUMN IF EXISTS target_start_ms;
ALTER TABLE video_tasks DROP COLUMN IF EXISTS target_end_ms;
ALTER TABLE video_tasks DROP COLUMN IF EXISTS total_parts;
ALTER TABLE video_tasks DROP COLUMN IF EXISTS completed_parts;
UPDATE video_tasks SET status = 'FAILED', error_message = COALESCE(error_message, '旧版本分段任务已停止，请重新提交视频')
WHERE status = 'PARTIAL';
ALTER TABLE video_tasks DROP CONSTRAINT IF EXISTS video_tasks_status_check;
ALTER TABLE video_tasks ADD CONSTRAINT video_tasks_status_check CHECK (status IN
    ('PENDING', 'PROCESSING', 'RETRYING', 'PAUSED', 'READY', 'FAILED', 'CANCELLED'));

-- 3. 待答请求只保留定位任务所需的 spec，不再保存时间区间和覆盖范围。
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = current_schema() AND table_name = 'messages' AND column_name = 'required_coverage')
       AND NOT EXISTS (SELECT 1 FROM information_schema.columns
               WHERE table_schema = current_schema() AND table_name = 'messages' AND column_name = 'request_spec') THEN
        ALTER TABLE messages RENAME COLUMN required_coverage TO request_spec;
    END IF;
END $$;
ALTER TABLE messages ALTER COLUMN request_spec SET DEFAULT '{}'::jsonb;
ALTER TABLE messages DROP COLUMN IF EXISTS requested_start_ms;
ALTER TABLE messages DROP COLUMN IF EXISTS requested_end_ms;
ALTER TABLE messages DROP COLUMN IF EXISTS corrected_by;

-- 4. 移除旧算法案例表。
DO $$
BEGIN
    IF to_regclass('visualizations') IS NOT NULL THEN
        ALTER TABLE visualizations DROP COLUMN IF EXISTS example_id;
    END IF;
END $$;
DROP TABLE IF EXISTS algorithm_examples;
