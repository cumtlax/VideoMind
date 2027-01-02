"""业务对象的数据库访问边界。

Agent、Workflow 和 RAG 只通过这些 Repository 访问数据库表，避免 SQL
散落在业务模块中。每个方法使用自己的事务边界，跨对象操作由上层显式
使用 storage.database.connection() 开启事务。
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.runtime.observability import trace_id
from videomind.storage import dispatch
from videomind.storage.database import PARSE_MS_SQL, connection
from videomind.storage.models import (
    SegmentDraft,
    SessionVideo,
    TaskDetails,
    TaskProgress,
    VideoRecord,
)


def _json(value: dict[str, Any] | list[Any] | None):
    return Jsonb(value or {})


class VideoRepository:
    def get(self, video_id: UUID) -> VideoRecord | None:
        with connection() as db:
            row = db.execute(
                "SELECT id,source,source_type,title,media_path,duration_ms FROM videos WHERE id=%s",
                (video_id,),
            ).fetchone()
        return VideoRecord(*row) if row else None


class ConversationRepository:
    def create(self, user_id: UUID, title: str | None = None, conversation_id: UUID | None = None) -> UUID:
        conversation_id = conversation_id or uuid4()
        with connection() as db:
            db.execute(
                "INSERT INTO conversations(id,user_id,title) VALUES(%s,%s,%s)",
                (conversation_id, user_id, title),
            )
        return conversation_id

    def get_or_create(self, user_id: UUID, title: str) -> UUID:
        with connection() as db, db.transaction():
            db.execute("SELECT id FROM users WHERE id=%s FOR UPDATE", (user_id,))
            row = db.execute(
                "SELECT id FROM conversations WHERE user_id=%s AND title=%s ORDER BY created_at LIMIT 1",
                (user_id, title),
            ).fetchone()
            if row:
                return row[0]
            return db.execute(
                "INSERT INTO conversations(id,user_id,title) VALUES(%s,%s,%s) RETURNING id",
                (uuid4(), user_id, title),
            ).fetchone()[0]


class UserRepository:
    def get_or_create(self, external_key: str) -> UUID:
        with connection() as db:
            row = db.execute(
                """
                INSERT INTO users(id,external_key) VALUES(%s,%s)
                ON CONFLICT(external_key) DO UPDATE SET external_key=excluded.external_key
                RETURNING id
                """,
                (uuid4(), external_key),
            ).fetchone()
        return row[0]


class TaskRepository:
    def active_cache_keys(self):
        from videomind.storage import cache

        with connection() as db:
            rows = db.execute("""SELECT DISTINCT v.id,v.source,v.source_type FROM videos v
                JOIN video_tasks t ON v.id=t.video_id
                WHERE t.status IN ('PENDING','PROCESSING','RETRYING','PAUSED')
                OR EXISTS (SELECT FROM messages m WHERE m.task_id=t.id AND
                    m.status IN ('WAITING_FOR_VIDEO','READY_TO_RUN','RUNNING'))""").fetchall()
        return set().union(*(cache.keys_for(*row) for row in rows))

    def progress(self, task_id: UUID) -> TaskProgress | None:
        with connection() as db:
            row = db.execute(
                """
                SELECT id,video_id,status,current_stage,updated_at
                FROM video_tasks WHERE id=%s
                """,
                (task_id,),
            ).fetchone()
        return TaskProgress(*row) if row else None

    def details(self, task_id: UUID) -> TaskDetails | None:
        with connection() as db:
            row = db.execute(
                """
                SELECT t.id,t.video_id,t.conversation_id,t.status,t.generation,t.delivery_state,
                       v.source,v.source_type,v.media_path,t.trace_id
                FROM video_tasks t JOIN videos v ON v.id=t.video_id
                WHERE t.id=%s
                """,
                (task_id,),
            ).fetchone()
        return TaskDetails(*row) if row else None

    def claim(self, task_id: UUID, generation: int) -> bool:
        with connection() as db:
            row = db.execute(
                """
                UPDATE video_tasks
                SET status='PROCESSING',delivery_state='CONFIRMED',next_retry_at=NULL,current_stage='PREPARING',started_at=coalesce(started_at,now()),
                    updated_at=now()
                WHERE id=%s AND generation=%s AND status IN ('PENDING','RETRYING','PROCESSING')
                    AND (next_retry_at IS NULL OR next_retry_at<=now())
                RETURNING id
                """,
                (task_id, generation),
            ).fetchone()
        return row is not None

    def record_failure(self, task_id, generation, error, delay):
        """原子提交失败或下一代待投递标记。已取消、过期的结果不再改写。"""
        with connection() as db:
            row = db.execute(
                """
                UPDATE video_tasks SET status=CASE WHEN %(retry)s THEN 'RETRYING' ELSE 'FAILED' END,
                    generation=generation+%(step)s,
                    delivery_state=CASE WHEN %(retry)s THEN 'PENDING' ELSE delivery_state END,
                    next_retry_at=CASE WHEN %(retry)s THEN now()+make_interval(secs=>%(seconds)s) END,
                    finished_at=CASE WHEN NOT %(retry)s THEN now() END,
                    updated_at=now(), error_message=%(error)s
                WHERE id=%(id)s AND generation=%(generation)s AND status='PROCESSING'
                RETURNING status
                """,
                {
                    "id": task_id,
                    "generation": generation,
                    "error": error,
                    "retry": delay is not None,
                    "seconds": delay or 0,
                    "step": int(delay is not None),
                },
            ).fetchone()
        return row[0] if row else None

    def pending_delivery(self, limit: int = 50):
        with connection() as db:
            return dispatch.eligible(db, limit)

    def videos_for_conversation(self, conversation_id: UUID, *, owner: UUID | None = None) -> list[SessionVideo]:
        # 编号取首次加入顺序，状态始终取同一会话的最新任务。
        with connection() as db:
            rows = db.execute(
                """
                WITH latest AS (
                    SELECT DISTINCT ON (video_id) *,
                           min(created_at) OVER (PARTITION BY video_id) AS first_seen
                    FROM video_tasks WHERE conversation_id=%s
                    ORDER BY video_id,created_at DESC,id DESC
                )
                SELECT v.id,v.title,v.duration_ms,t.id,t.status,t.current_stage,
                       t.error_message,v.source_type,c.current_video_id=v.id,
                       """ + PARSE_MS_SQL + """,
                       CASE WHEN v.source_type='ONLINE' AND v.source LIKE 'https://www.bilibili.com/video/%%'
                            THEN substring(v.source from '[?]p=([0-9]{1,6})$')::int END,
                       CASE WHEN v.source_type='ONLINE' THEN v.source END
                FROM latest t JOIN videos v ON v.id=t.video_id
                JOIN conversations c ON c.id=t.conversation_id
                JOIN users u ON u.id=c.user_id
                WHERE v.owner_id IS NOT DISTINCT FROM (CASE WHEN u.username IS NOT NULL THEN u.id END)
                  AND (%s::uuid IS NULL OR c.user_id=%s)
                ORDER BY t.first_seen,v.id
            """,
                (conversation_id, owner, owner),
            ).fetchall()
        return [SessionVideo(*row) for row in rows]

    def select_video(self, conversation_id, video_id):
        with connection() as db:
            if not db.execute(
                """
                UPDATE conversations SET current_video_id=%s,updated_at=now()
                WHERE id=%s AND EXISTS (SELECT FROM video_tasks
                    WHERE conversation_id=conversations.id AND video_id=%s)
            """,
                (video_id, conversation_id, video_id),
            ).rowcount:
                raise ValueError("视频不在当前会话中")

    def register(self, conversation_id, source, kind, title, fingerprint, *, attachment=None):
        """锁定会话，原子登记来源、关联、投递标记和当前选择。"""
        with connection() as db, db.transaction():
            owner = db.execute(
                """SELECT CASE WHEN u.username IS NOT NULL THEN u.id END
                   FROM conversations c JOIN users u ON c.user_id=u.id
                   WHERE c.id=%s FOR UPDATE OF c""",
                (conversation_id,),
            ).fetchone()
            if not owner:
                raise ValueError("会话不存在")
            video_id = db.execute(
                """INSERT INTO videos(id,owner_id,source,source_type,title,media_path)
                   VALUES(%s,%s,%s,%s,%s,%s)
                   ON CONFLICT(owner_id,source) DO UPDATE SET source=excluded.source RETURNING id""",
                (uuid4(), owner[0], source, kind, title, source if kind == "LOCAL" else None),
            ).fetchone()[0]
            previous = db.execute(
                """
                SELECT id,status,config_fingerprint FROM video_tasks
                WHERE video_id=%s AND conversation_id=%s ORDER BY created_at DESC,id DESC LIMIT 1
            """,
                (video_id, conversation_id),
            ).fetchone()
            reuse = previous and previous[1] not in ("FAILED", "CANCELLED", "PAUSED") and previous[2] == fingerprint
            task_id = previous[0] if reuse else uuid4()
            if not reuse:
                db.execute(
                    """
                    INSERT INTO video_tasks(id,video_id,conversation_id,status,current_stage,config_fingerprint,trace_id)
                    VALUES(%s,%s,%s,'PENDING','PREPARING',%s,%s)
                """,
                    (task_id, video_id, conversation_id, fingerprint, trace_id()),
                )
            # 每次发送都保留自己的文件名和时间。单独的 USER 行不参与问答记忆。
            if attachment and owner[0]:
                mid = uuid4()
                db.execute(
                    """INSERT INTO messages(id,turn_id,conversation_id,video_id,task_id,role,content,
                           artifacts,created_at,updated_at)
                       VALUES(%s,%s,%s,%s,%s,'USER',%s,%s,clock_timestamp(),clock_timestamp())""",
                    (mid, mid, conversation_id, video_id, task_id, attachment,
                     Jsonb([{"upload": kind, "trace_id": trace_id()}])),
                )
            db.execute(
                "UPDATE conversations SET current_video_id=%s,updated_at=now() WHERE id=%s",
                (video_id, conversation_id),
            )
        return video_id, task_id, bool(reuse)

    def set_media_info(self, video_id, title, duration_ms):
        with connection() as db:
            db.execute(
                "UPDATE videos SET title=coalesce(%s,title),duration_ms=%s WHERE id=%s",
                (title, duration_ms, video_id),
            )

    def update(self, task_id: UUID, **fields: Any) -> None:
        allowed = {
            "status",
            "current_stage",
            "generation",
            "delivery_state",
            "next_retry_at",
            "error_message",
            "started_at",
            "finished_at",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"不允许更新任务字段: {', '.join(sorted(unknown))}")
        if not fields:
            return
        assignments = ", ".join(
            "started_at=coalesce(started_at,%s)" if name == "started_at" else f"{name}=%s"
            for name in fields
        )
        with connection() as db:
            db.execute(
                f"UPDATE video_tasks SET {assignments},updated_at=now() WHERE id=%s AND status NOT IN ('CANCELLED','PAUSED')",
                (*fields.values(), task_id),
            )


class SegmentRepository:
    def write_batch(self, video_id, task_id, records: list[SegmentDraft]):
        """在同一任务内去重，按输入顺序返回片段 ID。"""
        if not records:
            return []
        args = [
            (uuid4(), video_id, task_id, r.segment_type, r.start_ms, r.end_ms, r.content,
             r.frame_path, r.confidence, r.is_generated, _json(r.metadata))
            for r in records
        ]
        with connection() as db, db.transaction(), db.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO video_segments(
                    id,video_id,task_id,segment_type,source_start_ms,source_end_ms,content,
                    frame_path,confidence,is_generated,metadata
                ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(video_id,task_id,segment_type,source_start_ms,source_end_ms,segment_digest(content))
                DO UPDATE SET frame_path=excluded.frame_path,
                    confidence=excluded.confidence,metadata=excluded.metadata
                WHERE video_segments.content=excluded.content
                RETURNING id
                """,
                args,
                returning=True,
            )
            ids = []
            while True:
                row = cur.fetchone()
                if row is None:
                    raise ValueError("片段摘要冲突，已取消本批写入")
                ids.append(row[0])
                if not cur.nextset():
                    return ids

    def evidence(
        self, conversation_id, task_id, *, start_ms=0, end_ms=None, segment_type="", limit=None, summary=False
    ):
        """只读取当前会话指定任务的片段，时间区间左闭右开。"""
        if start_ms < 0 or (end_ms is not None and end_ms <= start_ms):
            raise ValueError("请检查起止毫秒数")
        with connection() as db:
            return db.execute(
                """
                SELECT s.id,s.segment_type,s.source_start_ms,s.source_end_ms,s.content
                FROM video_segments s JOIN video_tasks t ON t.id=s.task_id AND t.video_id=s.video_id
                WHERE t.conversation_id=%s AND t.id=%s
                  AND greatest(s.source_end_ms,s.source_start_ms+1)>%s
                  AND s.source_start_ms<coalesce(%s,9223372036854775807)
                  AND (%s='' OR s.segment_type=%s)
                  AND (NOT %s OR s.segment_type IN ('SUBTITLE','ASR')
                       OR (s.segment_type IN ('FRAME_DESCRIPTION','OCR') AND s.metadata->>'sample'='no_speech'))
                ORDER BY s.source_start_ms,s.source_end_ms,s.id LIMIT %s
            """,
                (conversation_id, task_id, start_ms, end_ms, segment_type, segment_type, summary, limit),
            ).fetchall()

    def transcript(self, conversation_id, task_id, *, include_visual=False):
        if include_visual:
            return self.evidence(conversation_id, task_id, summary=True)
        return [r for r in self.evidence(conversation_id, task_id) if r[1] in ("ASR", "SUBTITLE")]


class VectorRepository:
    def hashes(self, ids, model, dimensions):
        with connection() as db:
            return dict(
                db.execute(
                    """
                SELECT segment_id,content_hash FROM video_vectors WHERE model=%s
                AND segment_id=ANY(%s::uuid[]) AND dimensions=%s AND vector_dims(embedding)=%s
            """,
                    (model, ids, dimensions, dimensions),
                ).fetchall()
            )

    def write_batch(self, model, rows):
        with connection() as db, db.transaction(), db.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO video_vectors(id,segment_id,model,dimensions,content_hash,embedding)
                VALUES(%s,%s,%s,%s,%s,%s)
                ON CONFLICT(segment_id,model) DO UPDATE SET dimensions=excluded.dimensions,
                    embedding=excluded.embedding,content_hash=excluded.content_hash,created_at=now()
            """,
                [(uuid4(), sid, model, len(vector), digest, vector) for sid, digest, vector in rows],
            )

    def ready_batch(self, after):
        with connection() as db:
            return db.execute(
                """
                SELECT s.id,s.content FROM video_segments s JOIN video_tasks t ON t.id=s.task_id
                WHERE t.status='READY' AND s.segment_type<>'SUMMARY'
                  AND (%s::uuid IS NULL OR s.id>%s)
                ORDER BY s.id LIMIT 256
            """,
                (after, after),
            ).fetchall()

    def nearest(self, ids, model, vector):
        # ids 来自同一会话的已授权证据快照。过滤先于 top-k，避免其他视频抢占名额。
        with connection() as db:
            return db.execute(
                """
                SELECT v.segment_id,1-(v.embedding <=> %s::public.vector) AS similarity,count(*) OVER ()
                FROM video_vectors v JOIN video_segments s ON s.id=v.segment_id
                WHERE v.model=%s AND v.segment_id=ANY(%s::uuid[])
                  AND v.dimensions=%s AND vector_dims(v.embedding)=%s
                  AND v.content_hash=encode(sha256(convert_to(s.content,'UTF8')),'hex')
                ORDER BY similarity DESC NULLS LAST,s.source_start_ms,v.segment_id LIMIT 20
            """,
                (vector, model, ids, len(vector), len(vector)),
            ).fetchall()
