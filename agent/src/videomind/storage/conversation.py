"""会话行锁只覆盖短事务。模型调用期间不持锁。"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.storage.database import connection


@dataclass(frozen=True)
class Turn:
    id: UUID
    question: str
    answer: str
    scope: list
    evidence: list
    indexed: bool
    invalidated: bool
    time: datetime

    def text(self):
        return f"用户 {self.question}\n助手 {self.answer}"


class MemoryStore:
    def __init__(self, session):
        self.session = session

    def version(self):
        with connection() as db:
            return db.execute(
                "SELECT memory_version FROM conversations WHERE id=%s", (self.session,)
            ).fetchone()[0]

    @contextmanager
    def locked(self, version):
        with connection() as db, db.transaction():
            row = db.execute(
                "SELECT memory_version FROM conversations WHERE id=%s FOR UPDATE",
                (self.session,),
            ).fetchone()
            if not row or (version is not None and row[0] != version):
                raise ValueError("会话已变化，本次操作取消，请重试。")
            yield db

    def touch(self, db, *, invalidate=False):
        # 仅清空和纠错使在途问答失效。普通追加仍在会话行锁下串行提交。
        db.execute(
            """UPDATE conversations SET memory_version=memory_version+%s,
               updated_at=clock_timestamp() WHERE id=%s""",
            (int(invalidate), self.session),
        )

    def clear_snapshot(self):
        with connection() as db:
            return db.execute(
                "SELECT memory_version,updated_at FROM conversations WHERE id=%s",
                (self.session,),
            ).fetchone()

    def clear(self, version, updated_at=None):
        with self.locked(version) as db:
            if (
                updated_at is not None
                and db.execute(
                    "SELECT updated_at FROM conversations WHERE id=%s", (self.session,)
                ).fetchone()[0]
                != updated_at
            ):
                raise ValueError("确认期间会话已变化，请重新确认清空。")
            db.execute("DELETE FROM messages WHERE conversation_id=%s", (self.session,))
            self.touch(db, invalidate=True)

    def save(
        self,
        video,
        question,
        answer,
        evidence,
        *,
        scope=None,
        version=None,
        correction=None,
        artifacts=None,
        follow_video=None,
    ):
        scope = sorted(
            set(
                scope
                or [UUID(r["video_id"]) for r in evidence if r.get("video_id")]
                or ([video] if video else [])
            )
        )
        turn = uuid4()
        with self.locked(version) as db:
            # 仅跟随本轮单视频证据。生成期间用户手动切换或上传后，不覆盖新选择。
            if follow_video is not None and follow_video != video:
                db.execute(
                    """UPDATE conversations SET current_video_id=%s
                    WHERE id=%s AND current_video_id IS NOT DISTINCT FROM %s
                    AND EXISTS (SELECT 1 FROM video_tasks WHERE conversation_id=%s AND video_id=%s)""",
                    (follow_video, self.session, video, self.session, follow_video),
                )
            if correction:
                changed = db.execute(
                    """UPDATE messages SET invalidated=true,corrected_by=%s,memory_vector=NULL,memory_model=NULL
                    WHERE conversation_id=%s AND scope=%s::uuid[] AND turn_id=%s AND NOT invalidated""",
                    (turn, self.session, scope, correction),
                )
                if changed.rowcount != 2:
                    raise ValueError("无法确认需要更正的问答。")
                db.execute(
                    "DELETE FROM messages WHERE conversation_id=%s AND %s=ANY(summary_sources)",
                    (self.session, correction),
                )
            for role, body, refs, files in (
                ("USER", question, [], []),
                ("ASSISTANT", answer, evidence, artifacts or []),
            ):
                db.execute(
                    """INSERT INTO messages(id,conversation_id,video_id,turn_id,scope,role,content,evidence,artifacts,created_at)
                    VALUES(%s,%s,%s,%s,%s::uuid[],%s,%s,%s,%s,clock_timestamp())""",
                    (
                        uuid4(),
                        self.session,
                        scope[0] if len(scope) == 1 else None,
                        turn,
                        scope,
                        role,
                        body,
                        Jsonb(refs),
                        Jsonb(files),
                    ),
                )
            self.touch(db, invalidate=bool(correction))
        return turn

    def turns(self, scope=None, model="", limit=None, offset=0, before=None):
        with connection() as db:
            rows = db.execute(
                """SELECT a.turn_id,q.content,a.content,a.scope,a.evidence,
                (a.memory_model=%s AND a.memory_vector IS NOT NULL),a.invalidated,a.created_at
                FROM messages a JOIN messages q ON q.conversation_id=a.conversation_id AND q.turn_id=a.turn_id
                WHERE a.conversation_id=%s AND q.role='USER' AND a.role='ASSISTANT'
                AND a.status='COMPLETED' AND q.status='COMPLETED'
                AND (%s::timestamptz IS NULL OR a.created_at<%s)
                AND (%s::uuid[] IS NULL OR (a.scope=%s::uuid[] AND NOT a.invalidated AND NOT q.invalidated))
                ORDER BY a.created_at DESC,a.id DESC LIMIT %s OFFSET %s""",
                (model, self.session, before, before, scope, scope, limit, offset),
            ).fetchall()
        return [Turn(*r) for r in reversed(rows)]

    def scopes(self):
        with connection() as db:
            return [
                r[0]
                for r in db.execute(
                    """
                SELECT DISTINCT scope FROM messages WHERE conversation_id=%s AND role='ASSISTANT'
                AND turn_id IS NOT NULL AND status='COMPLETED' AND NOT invalidated ORDER BY scope
            """,
                    (self.session,),
                )
            ]

    def summary(self, scope):
        with connection() as db:
            return db.execute(
                """SELECT content,summary_sources FROM messages
                WHERE conversation_id=%s AND scope=%s::uuid[] AND role='SYSTEM' AND summary_sources IS NOT NULL
                ORDER BY created_at DESC LIMIT 1""",
                (self.session, scope),
            ).fetchone()

    def summarize(self, scope, ids, content, version):
        with self.locked(version) as db:
            n = db.execute(
                """SELECT count(*) FROM messages WHERE conversation_id=%s AND scope=%s::uuid[]
                AND turn_id=ANY(%s) AND role IN ('USER','ASSISTANT') AND NOT invalidated AND status='COMPLETED'""",
                (self.session, scope, ids),
            ).fetchone()[0]
            if n != 2 * len(ids):
                raise ValueError("摘要来源已改变")
            previous = db.execute(
                """SELECT summary_sources FROM messages WHERE conversation_id=%s
                AND scope=%s::uuid[] AND summary_sources IS NOT NULL""",
                (self.session, scope),
            ).fetchone()
            if previous and previous[0] != ids[: len(previous[0])]:
                raise ValueError("已有更新的摘要，请重试。")
            db.execute(
                "DELETE FROM messages WHERE conversation_id=%s AND scope=%s::uuid[] AND summary_sources IS NOT NULL",
                (self.session, scope),
            )
            db.execute(
                """INSERT INTO messages(id,conversation_id,scope,role,content,summary_sources)
                VALUES(%s,%s,%s::uuid[],'SYSTEM',%s,%s)""",
                (uuid4(), self.session, scope, content, ids),
            )
            self.touch(db)
        return version

    def vectors(self, scope, model, pairs):
        with connection() as db, db.transaction(), db.cursor() as cur:
            cur.executemany(
                """UPDATE messages SET memory_vector=%s,memory_model=%s
                WHERE conversation_id=%s AND scope=%s::uuid[] AND turn_id=%s AND role='ASSISTANT'
                AND NOT invalidated""",
                [(vec, model, self.session, scope, key) for key, vec in pairs],
            )

    def nearest(self, scope, model, ids, vector):
        with connection() as db:
            return db.execute(
                """SELECT turn_id,1-(memory_vector <=> %s::public.vector) AS score
                FROM messages WHERE conversation_id=%s AND scope=%s::uuid[] AND memory_model=%s
                AND turn_id=ANY(%s) AND NOT invalidated AND memory_vector IS NOT NULL AND role='ASSISTANT'
                ORDER BY score DESC LIMIT 8""",
                (vector, self.session, scope, model, ids),
            ).fetchall()
