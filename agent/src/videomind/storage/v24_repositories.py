"""v24 业务对象的数据库访问边界。

Agent、Workflow 和 RAG 只通过这些 Repository 访问 v24 表，避免 SQL
散落在业务模块中。每个方法使用自己的事务边界，跨对象操作由上层显式
使用 v24_database.connection() 开启事务。
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.storage.v24_database import connection
from videomind.storage.v24_models import (
    MessageRecord,
    SessionVideo,
    TaskDetails,
    TaskProgress,
    VideoRecord,
)


def _json(value: dict[str, Any] | list[Any] | None):
    return Jsonb(value or {})


class VideoRepository:
    def create(
        self,
        source: str,
        source_type: str,
        title: str,
        *,
        media_path: str | None = None,
        duration_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
        video_id: UUID | None = None,
    ) -> VideoRecord:
        video_id = video_id or uuid4()
        with connection() as db:
            row = db.execute(
                """
                INSERT INTO videos(id,source,source_type,title,media_path,duration_ms,metadata)
                VALUES(%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(source) DO UPDATE SET title=excluded.title,
                    media_path=coalesce(excluded.media_path,videos.media_path),
                    duration_ms=coalesce(excluded.duration_ms,videos.duration_ms),
                    metadata=excluded.metadata
                RETURNING id,source,source_type,title,media_path,duration_ms
                """,
                (video_id, source, source_type, title, media_path, duration_ms, _json(metadata)),
            ).fetchone()
        return VideoRecord(*row)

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
    def create(
        self,
        video_id: UUID,
        *,
        config_fingerprint: str,
        conversation_id: UUID | None = None,
        target_start_ms: int | None = None,
        target_end_ms: int | None = None,
        task_id: UUID | None = None,
    ) -> UUID:
        task_id = task_id or uuid4()
        with connection() as db:
            db.execute(
                """
                INSERT INTO video_tasks(
                    id,video_id,conversation_id,status,current_stage,target_start_ms,target_end_ms,
                    config_fingerprint
                ) VALUES(%s,%s,%s,'PENDING','PREPARING',%s,%s,%s)
                """,
                (task_id, video_id, conversation_id, target_start_ms, target_end_ms, config_fingerprint),
            )
        return task_id

    def progress(self, task_id: UUID) -> TaskProgress | None:
        with connection() as db:
            row = db.execute(
                """
                SELECT id,video_id,status,current_stage,total_parts,completed_parts,updated_at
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
                       v.source,v.source_type,v.media_path,t.config_fingerprint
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
                SET status='PROCESSING',delivery_state='CONFIRMED',current_stage='PREPARING',started_at=coalesce(started_at,now()),
                    updated_at=now()
                WHERE id=%s AND generation=%s AND status IN ('PENDING','RETRYING','PARTIAL','PROCESSING')
                    AND (next_retry_at IS NULL OR next_retry_at<=now())
                RETURNING id
                """,
                (task_id, generation),
            ).fetchone()
        return row is not None

    def mark_published(self, task_id: UUID, generation: int) -> bool:
        with connection() as db:
            row = db.execute(
                """
                UPDATE video_tasks SET delivery_state='CONFIRMED',updated_at=now()
                WHERE id=%s AND generation=%s RETURNING id
                """,
                (task_id, generation),
            ).fetchone()
        return row is not None

    def pending_delivery(self, limit: int = 50):
        with connection() as db:
            return db.execute(
                """
                SELECT id,generation FROM video_tasks
                WHERE status IN ('PENDING','RETRYING')
                  AND delivery_state <> 'CONFIRMED'
                  AND (next_retry_at IS NULL OR next_retry_at <= now())
                ORDER BY created_at,id LIMIT %s
                """,
                (limit,),
            ).fetchall()

    def videos_for_conversation(self, conversation_id: UUID) -> list[SessionVideo]:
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
                       t.total_parts,t.completed_parts,t.error_message,
                       ARRAY(SELECT ARRAY[p.start_ms,p.end_ms] FROM video_parts p
                             WHERE p.task_id=t.id AND p.status='READY' ORDER BY p.start_ms),
                       v.source_type,c.current_video_id=v.id
                FROM latest t JOIN videos v ON v.id=t.video_id
                JOIN conversations c ON c.id=t.conversation_id
                ORDER BY t.first_seen,v.id
            """,
                (conversation_id,),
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

    def register(self, conversation_id, source, kind, title, fingerprint):
        """锁定会话，原子登记来源、关联、投递标记和当前选择。"""
        with connection() as db, db.transaction():
            db.execute("SELECT id FROM conversations WHERE id=%s FOR UPDATE", (conversation_id,))
            video_id = db.execute(
                """
                INSERT INTO videos(id,source,source_type,title,media_path) VALUES(%s,%s,%s,%s,%s)
                ON CONFLICT(source) DO UPDATE SET source=excluded.source RETURNING id
            """,
                (uuid4(), source, kind, title, source if kind == "LOCAL" else None),
            ).fetchone()[0]
            previous = db.execute(
                """
                SELECT id,status,config_fingerprint FROM video_tasks
                WHERE video_id=%s AND conversation_id=%s ORDER BY created_at DESC,id DESC LIMIT 1
            """,
                (video_id, conversation_id),
            ).fetchone()
            reuse = previous and previous[1] not in ("FAILED", "CANCELLED") and previous[2] == fingerprint
            task_id = previous[0] if reuse else uuid4()
            if not reuse:
                db.execute(
                    """
                    INSERT INTO video_tasks(id,video_id,conversation_id,status,current_stage,config_fingerprint)
                    VALUES(%s,%s,%s,'PENDING','PREPARING',%s)
                """,
                    (task_id, video_id, conversation_id, fingerprint),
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
            "total_parts",
            "completed_parts",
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
            "started_at=coalesce(started_at,%s)" if name == "started_at" else f"{name}=%s" for name in fields
        )
        with connection() as db:
            db.execute(
                f"UPDATE video_tasks SET {assignments},updated_at=now() WHERE id=%s AND status<>'CANCELLED'",
                (*fields.values(), task_id),
            )


class PartRepository:
    def create(
        self,
        task_id: UUID,
        video_id: UUID,
        part_number: int,
        start_ms: int,
        end_ms: int,
        *,
        status: str = "PENDING",
        metadata: dict[str, Any] | None = None,
        part_id: UUID | None = None,
    ) -> UUID:
        part_id = part_id or uuid4()
        with connection() as db:
            row = db.execute(
                """
                INSERT INTO video_parts(
                    id,task_id,video_id,part_number,start_ms,end_ms,status,metadata
                ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(task_id,part_number) DO UPDATE SET
                    start_ms=excluded.start_ms,end_ms=excluded.end_ms,
                    metadata=excluded.metadata,updated_at=now()
                RETURNING id
                """,
                (part_id, task_id, video_id, part_number, start_ms, end_ms, status, _json(metadata)),
            ).fetchone()
        return row[0]

    def get(self, task_id: UUID, part_number: int):
        with connection() as db:
            return db.execute(
                """
                SELECT id,part_number,start_ms,end_ms,status,error_message
                FROM video_parts WHERE task_id=%s AND part_number=%s
                """,
                (task_id, part_number),
            ).fetchone()

    def update(self, part_id: UUID, status: str, *, error_message: str | None = None) -> None:
        with connection() as db:
            db.execute(
                "UPDATE video_parts SET status=%s,error_message=%s,updated_at=now() WHERE id=%s",
                (status, error_message, part_id),
            )


class SegmentRepository:
    def create(
        self,
        video_id: UUID,
        segment_type: str,
        start_ms: int,
        end_ms: int,
        content: str,
        *,
        part_id: UUID | None = None,
        frame_path: str | None = None,
        confidence: float | None = None,
        is_generated: bool = False,
        parent_part_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        segment_id: UUID | None = None,
    ) -> UUID:
        segment_id = segment_id or uuid4()
        return self.write_batch(
            video_id,
            part_id,
            [
                (
                    segment_type,
                    start_ms,
                    end_ms,
                    content,
                    frame_path,
                    confidence,
                    is_generated,
                    parent_part_id,
                    metadata,
                    segment_id,
                )
            ],
        )[0]

    def write_batch(self, video_id, part_id, records):
        """同一分段一笔事务，使用 psycopg 管线批量提交，按输入顺序返回去重后的 ID。"""
        if not records:
            return []
        args = [
            (
                sid or uuid4(),
                video_id,
                part_id,
                kind,
                start,
                end,
                text,
                path,
                confidence,
                generated,
                parent,
                _json(metadata),
            )
            for kind, start, end, text, path, confidence, generated, parent, metadata, sid in records
        ]
        with connection() as db, db.transaction(), db.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO video_segments(
                    id,video_id,part_id,segment_type,source_start_ms,source_end_ms,content,
                    frame_path,confidence,is_generated,parent_part_id,metadata
                ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT(video_id,part_id,segment_type,source_start_ms,source_end_ms,content)
                DO UPDATE SET part_id=excluded.part_id,frame_path=excluded.frame_path,
                    confidence=excluded.confidence,metadata=excluded.metadata
                RETURNING id
                """,
                args,
                returning=True,
            )
            ids = [cur.fetchone()[0]]
            while cur.nextset():
                ids.append(cur.fetchone()[0])
            return ids

    def evidence(
        self, conversation_id, task_id, *, query="", start_ms=0, end_ms=None, segment_type="", limit=None
    ):
        """只读取当前会话指定任务中已提交分段，时间区间左闭右开。"""
        if start_ms < 0 or (end_ms is not None and end_ms <= start_ms):
            raise ValueError("请检查起止毫秒数")
        with connection() as db:
            return db.execute(
                """
                SELECT s.id,s.segment_type,s.source_start_ms,s.source_end_ms,s.content
                FROM video_segments s JOIN video_parts p ON p.id=s.part_id AND p.video_id=s.video_id
                JOIN video_tasks t ON t.id=p.task_id AND t.video_id=s.video_id
                WHERE t.conversation_id=%s AND t.id=%s AND p.status='READY'
                  AND greatest(s.source_end_ms,s.source_start_ms+1)>%s
                  AND s.source_start_ms<coalesce(%s,9223372036854775807)
                  AND (%s='' OR s.segment_type=%s)
                  AND strpos(lower(s.content),lower(%s))>0
                ORDER BY s.source_start_ms,s.source_end_ms,s.id LIMIT %s
            """,
                (conversation_id, task_id, start_ms, end_ms, segment_type, segment_type, query, limit),
            ).fetchall()

    def count_for_task(self, task_id):
        with connection() as db:
            return db.execute(
                """
                SELECT count(*) FROM video_segments s JOIN video_parts p ON p.id=s.part_id
                WHERE p.task_id=%s AND p.status='READY'
            """,
                (task_id,),
            ).fetchone()[0]

    def for_video(self, video_id: UUID, *, segment_type: str | None = None):
        query = """
            SELECT id,part_id,segment_type,source_start_ms,source_end_ms,content,
                   frame_path,confidence,is_generated,parent_part_id,metadata
            FROM video_segments WHERE video_id=%s
        """
        args: list[Any] = [video_id]
        if segment_type:
            query += " AND segment_type=%s"
            args.append(segment_type)
        query += " ORDER BY source_start_ms,source_end_ms,id"
        with connection() as db:
            return db.execute(query, args).fetchall()


class VectorRepository:
    def hashes(self, ids, model):
        with connection() as db:
            return dict(
                db.execute(
                    """
                SELECT segment_id,content_hash FROM video_vectors WHERE model=%s
                AND segment_id=ANY(%s::uuid[]) AND dimensions=384 AND vector_dims(embedding)=384
            """,
                    (model, ids),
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
                SELECT s.id,s.content FROM video_segments s JOIN video_parts p
                    ON s.part_id=p.id AND s.video_id=p.video_id
                WHERE p.status='READY' AND s.segment_type<>'SUMMARY'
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

    def upsert(
        self,
        segment_id: UUID,
        model: str,
        dimensions: int,
        content_hash: str,
        embedding: Any,
        *,
        vector_id: UUID | None = None,
    ) -> UUID:
        vector_id = vector_id or uuid4()
        with connection() as db:
            row = db.execute(
                """
                INSERT INTO video_vectors(
                    id,segment_id,model,dimensions,content_hash,embedding
                ) VALUES(%s,%s,%s,%s,%s,%s)
                ON CONFLICT(segment_id,model) DO UPDATE SET
                    dimensions=excluded.dimensions,content_hash=excluded.content_hash,
                    embedding=excluded.embedding,created_at=now()
                RETURNING id
                """,
                (vector_id, segment_id, model, dimensions, content_hash, embedding),
            ).fetchone()
        return row[0]


class MessageRepository:
    def add(
        self,
        conversation_id: UUID,
        role: str,
        content: str,
        *,
        video_id: UUID | None = None,
        task_id: UUID | None = None,
        status: str = "COMPLETED",
        requested_start_ms: int | None = None,
        requested_end_ms: int | None = None,
        required_coverage: dict[str, Any] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        message_id: UUID | None = None,
    ) -> MessageRecord:
        message_id = message_id or uuid4()
        with connection() as db, db.transaction():
            db.execute(
                "UPDATE conversations SET memory_version=memory_version+1 WHERE id=%s", (conversation_id,)
            )
            row = db.execute(
                """
                INSERT INTO messages(
                    id,conversation_id,video_id,task_id,role,content,status,
                    requested_start_ms,requested_end_ms,required_coverage,evidence
                ) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING id,conversation_id,role,content,status,video_id,task_id
                """,
                (
                    message_id,
                    conversation_id,
                    video_id,
                    task_id,
                    role,
                    content,
                    status,
                    requested_start_ms,
                    requested_end_ms,
                    _json(required_coverage),
                    Jsonb(evidence or []),
                ),
            ).fetchone()
        return MessageRecord(*row)

    def pending_for_video(self, video_id: UUID) -> list[MessageRecord]:
        with connection() as db:
            rows = db.execute(
                """
                SELECT id,conversation_id,role,content,status,video_id,task_id
                FROM messages
                WHERE video_id=%s AND status IN ('WAITING_FOR_VIDEO','READY_TO_RUN','RUNNING')
                ORDER BY created_at
                """,
                (video_id,),
            ).fetchall()
        return [MessageRecord(*row) for row in rows]

    def save_turn(self, conversation_id, video_id, question, answer, evidence, **kwargs):
        from videomind.storage.conversation import MemoryStore

        return MemoryStore(conversation_id).save(video_id, question, answer, evidence, **kwargs)

    def recent(self, conversation_id: UUID, limit: int = 10):
        with connection() as db:
            return db.execute(
                """
                SELECT id,role,content,status,video_id,created_at
                FROM messages WHERE conversation_id=%s
                ORDER BY created_at DESC LIMIT %s
                """,
                (conversation_id, limit),
            ).fetchall()
