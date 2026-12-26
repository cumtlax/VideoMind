"""待答请求和原始问答共用一条 USER 消息。只有持有 Worker 锁的进程执行恢复。"""

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.storage.conversation import MemoryStore
from videomind.storage.v24_database import connection


@dataclass(frozen=True)
class Request:
    id: UUID
    session: UUID
    video: UUID
    task: UUID
    question: str
    spec: dict
    created: datetime


def enqueue(store, version, question, row, spec):
    key = sha256(
        (str(row.task_id) + " " + " ".join(question.split()) + str(spec["tasks"])).encode()
    ).hexdigest()
    mid = uuid4()
    with store.locked(version) as db:
        existing = db.execute(
            """SELECT status FROM messages WHERE conversation_id=%s
          AND request_key=%s AND status<>'FAILED'""",
            (store.session, key),
        ).fetchone()
        if existing:
            return (
                "已自动回答，可在 /history 中查看。"
                if existing[0] == "COMPLETED"
                else "该问题已在等待或处理，无需重复提交。"
            )
        db.execute(
            """INSERT INTO messages(id,turn_id,conversation_id,video_id,task_id,role,content,
        status,requested_start_ms,requested_end_ms,required_coverage,request_key,scope)
        VALUES(%s,%s,%s,%s,%s,'USER',%s,'WAITING_FOR_VIDEO',%s,%s,%s,%s,%s)""",
            (
                mid,
                mid,
                store.session,
                row.id,
                row.task_id,
                question,
                spec.get("start"),
                spec.get("end"),
                Jsonb(spec),
                key,
                sorted(UUID(k) for k in spec["tasks"]),
            ),
        )
        store.bump(db)
    return f"「{row.title}」资料尚未覆盖所需范围，问题已保存，资料就绪后会自动回答。"


def recover():
    with connection() as db:
        db.execute("""UPDATE messages SET status='READY_TO_RUN',updated_at=now()
            WHERE request_key IS NOT NULL AND status='RUNNING'""")


def waiting():
    with connection() as db:
        return [
            Request(*r)
            for r in db.execute("""SELECT id,conversation_id,video_id,task_id,content,
            required_coverage,created_at FROM messages WHERE request_key IS NOT NULL
            AND status IN ('WAITING_FOR_VIDEO','READY_TO_RUN') ORDER BY created_at""")
        ]


def claim(request):
    with connection() as db:
        db.execute(
            """UPDATE messages SET status='READY_TO_RUN',updated_at=now()
            WHERE id=%s AND status='WAITING_FOR_VIDEO'""",
            (request.id,),
        )
        return (
            db.execute(
                """UPDATE messages SET status='RUNNING',updated_at=now()
            WHERE id=%s AND status='READY_TO_RUN' RETURNING id""",
                (request.id,),
            ).fetchone()
            is not None
        )


def finish(req, answer=None, evidence=(), artifacts=(), *, error=None):
    store = MemoryStore(req.session)
    with store.locked(None) as db:
        # /clear 已删除请求时不允许重新插入回答。回写与完成标记原子提交。
        row = db.execute(
            """UPDATE messages SET status=%s,reply_error=%s,updated_at=clock_timestamp()
            WHERE id=%s AND conversation_id=%s AND task_id=%s AND status='RUNNING' RETURNING scope""",
            ("FAILED" if error else "COMPLETED", error, req.id, req.session, req.task),
        ).fetchone()
        if not row:
            return False
        if not error:
            db.execute(
                """INSERT INTO messages(id,turn_id,conversation_id,video_id,task_id,scope,role,
               content,evidence,artifacts,created_at) VALUES(%s,%s,%s,%s,%s,%s,'ASSISTANT',%s,%s,%s,clock_timestamp())""",
                (
                    uuid4(),
                    req.id,
                    req.session,
                    req.video,
                    req.task,
                    row[0],
                    answer,
                    Jsonb(evidence),
                    Jsonb(artifacts),
                ),
            )
        store.bump(db)
        return True


def notices(session, *, include_waiting=False):
    with connection() as db:
        return db.execute(
            """SELECT q.id,v.title,q.content,q.status,q.reply_error,a.content
          FROM messages q JOIN videos v ON v.id=q.video_id
          LEFT JOIN messages a ON a.conversation_id=q.conversation_id AND a.turn_id=q.id AND a.role='ASSISTANT'
          WHERE q.conversation_id=%s AND q.request_key IS NOT NULL AND q.notified_at IS NULL
            AND (%s OR q.status IN ('COMPLETED','FAILED')) ORDER BY q.created_at""",
            (session, include_waiting),
        ).fetchall()


def acknowledge(session, mid):
    with connection() as db:
        db.execute(
            """UPDATE messages SET notified_at=now() WHERE conversation_id=%s AND id=%s
                     AND status IN ('COMPLETED','FAILED')""",
            (session, mid),
        )


def for_task(session, task):
    with connection() as db:
        return db.execute(
            """SELECT status,content FROM messages WHERE conversation_id=%s
            AND task_id=%s AND request_key IS NOT NULL AND status IN
            ('WAITING_FOR_VIDEO','READY_TO_RUN','RUNNING') ORDER BY created_at""",
            (session, task),
        ).fetchall()
