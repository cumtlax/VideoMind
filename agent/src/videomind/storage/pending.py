"""待答请求和原始问答共用一条 USER 消息。只有持有 Worker 锁的进程执行恢复。"""

import json
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection


@dataclass
class Request:
    id: UUID
    session: UUID
    video: UUID
    task: UUID
    question: str
    spec: dict
    created: datetime
    usage: dict = field(default_factory=dict, compare=False)
    claimed_at: datetime | None = field(default=None, compare=False)


def enqueue(store, version, question, row, spec, *, steps=()) -> tuple[UUID, str, bool]:
    """返回轮次 ID、当前状态和是否新建，重复请求沿用已有轮次。"""
    identity = [
        " ".join(question.split()),
        spec["tasks"],
        spec.get("needs", spec),
        spec["vision"],
        spec.get("current"),
    ]
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    mid = uuid4()
    with store.locked(version) as db:
        existing = db.execute(
            """SELECT turn_id,status FROM messages WHERE conversation_id=%s
          AND request_key=%s AND status<>'FAILED'""",
            (store.session, key),
        ).fetchone()
        if existing:
            return existing[0], existing[1], False
        db.execute(
            """INSERT INTO messages(id,turn_id,conversation_id,video_id,task_id,role,content,
        status,requested_start_ms,requested_end_ms,required_coverage,request_key,scope,artifacts)
        VALUES(%s,%s,%s,%s,%s,'USER',%s,'WAITING_FOR_VIDEO',%s,%s,%s,%s,%s,%s)""",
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
                Jsonb([{"steps": steps}]),
            ),
        )
        store.touch(db)
    return mid, "WAITING_FOR_VIDEO", True


def recover(leader=None):
    # Worker 使用持有协调锁的连接。锁连接断开时，旧线程不能再重置新协调者的请求。
    with nullcontext(leader) if leader is not None else connection() as db:
        db.execute("""UPDATE messages SET status='READY_TO_RUN',updated_at=GREATEST(updated_at,clock_timestamp())
            WHERE request_key IS NOT NULL AND status='RUNNING'""")


def waiting():
    with connection() as db:
        return [
            Request(*r)
            for r in db.execute("""SELECT id,conversation_id,video_id,task_id,content,
            required_coverage,created_at FROM messages WHERE request_key IS NOT NULL
            AND status IN ('WAITING_FOR_VIDEO','READY_TO_RUN') ORDER BY created_at""")
        ]


def claim(request, leader=None):
    # 同一行的领取时间严格递增，允许无表结构变更地识别失效的旧领取。
    with nullcontext(leader) if leader is not None else connection() as db:
        row = db.execute(
            """UPDATE messages SET status='RUNNING',artifacts='[]'::jsonb,
               updated_at=GREATEST(clock_timestamp(), updated_at + interval '1 microsecond')
               WHERE id=%s AND status IN ('WAITING_FOR_VIDEO','READY_TO_RUN')
               RETURNING updated_at""",
            (request.id,),
        ).fetchone()
    if not row:
        return False
    request.claimed_at = row[0]
    return True


def progress(req, steps):
    """只允许当前领取者推进续答进度。更新时间同时用作 SSE 游标和领取凭据。"""
    with connection() as db:
        row = db.execute(
            """UPDATE messages SET artifacts=%s,
                   updated_at=GREATEST(clock_timestamp(),updated_at+interval '1 microsecond')
               WHERE id=%s AND conversation_id=%s AND status='RUNNING' AND updated_at=%s
               RETURNING updated_at""",
            (Jsonb([{"steps": steps}]), req.id, req.session, req.claimed_at),
        ).fetchone()
    if not row:
        raise ValueError("本轮续答已失效")
    req.claimed_at = row[0]


def finish(req, answer=None, evidence=(), artifacts=(), *, error=None):
    store = MemoryStore(req.session)
    with store.locked(None) as db:
        # 与 register 共用会话锁，避免生成后到提交前来源被替换。
        if not error:
            latest = db.execute(
                """SELECT DISTINCT ON (video_id) video_id,id FROM video_tasks
                   WHERE conversation_id=%s AND video_id=ANY(%s::uuid[])
                   ORDER BY video_id,created_at DESC,id DESC""",
                (req.session, list(req.spec["tasks"])),
            ).fetchall()
            if {str(v): str(t) for v, t in latest} != req.spec["tasks"]:
                error = "来源已变更，请按新视频重新提问。"
        # /clear 已删除请求时不允许重新插入回答。回写与完成标记原子提交。
        row = db.execute(
            """UPDATE messages SET status=%s,reply_error=%s,updated_at=clock_timestamp(),
            artifacts=CASE WHEN %s THEN artifacts ELSE '[]'::jsonb END || %s
            WHERE id=%s AND conversation_id=%s AND task_id=%s AND status='RUNNING' AND updated_at=%s RETURNING scope""",
            (
                "FAILED" if error else "COMPLETED",
                error,
                bool(error),
                Jsonb([{"usage": req.usage}] if req.usage else []),
                req.id,
                req.session,
                req.task,
                req.claimed_at,
            ),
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
        store.touch(db)
        return True


def notices(session, *, include_waiting=False):
    with connection() as db:
        return db.execute(
            """SELECT q.id,v.title,q.content,q.status,q.reply_error,a.content,q.artifacts->-1->'usage'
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
            AND (task_id=%s OR EXISTS (
                SELECT FROM jsonb_each_text(required_coverage->'tasks') AS target
                WHERE target.value=%s
            ))
            AND request_key IS NOT NULL AND status IN
            ('WAITING_FOR_VIDEO','READY_TO_RUN','RUNNING') ORDER BY created_at""",
            (session, task, str(task)),
        ).fetchall()
