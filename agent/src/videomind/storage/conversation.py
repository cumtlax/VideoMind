"""会话行锁只覆盖短事务。模型调用期间不持锁。"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.storage import learning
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
        self.client_turn = None
        self.signature = None

    def replay(self):
        """与问答一起提交的客户端标识，清空会话后自然失效。"""
        with connection() as db:
            return db.execute(
                """SELECT q.required_coverage->>'signature',q.status,a.content,a.evidence,a.artifacts
                   FROM messages q LEFT JOIN messages a ON a.conversation_id=q.conversation_id
                     AND a.turn_id=q.turn_id AND a.role='ASSISTANT'
                   WHERE q.conversation_id=%s AND q.turn_id=%s AND q.role='USER'""",
                (self.session, self.client_turn),
            ).fetchone()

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
            learning.clear_for_conversation(db, self.session)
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
        drafts=(),
    ):
        scope = sorted(
            set(
                scope
                or [UUID(r["video_id"]) for r in evidence if r.get("video_id")]
                or ([video] if video else [])
            )
        )
        turn = self.client_turn or uuid4()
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
            refs = learning.persist(db, self.session, turn, drafts) if drafts else []
            assistant_files = list(artifacts or [])
            if refs:
                assistant_files.append({"learning_artifacts": refs})
            for role, body, sources, files in (
                ("USER", question, [], []),
                ("ASSISTANT", answer, evidence, assistant_files),
            ):
                db.execute(
                    """INSERT INTO messages(id,conversation_id,video_id,turn_id,scope,role,content,evidence,artifacts,created_at,required_coverage)
                    VALUES(%s,%s,%s,%s,%s::uuid[],%s,%s,%s,%s,clock_timestamp(),%s)""",
                    (
                        uuid4(),
                        self.session,
                        scope[0] if len(scope) == 1 else None,
                        turn,
                        scope,
                        role,
                        body,
                        Jsonb(sources),
                        Jsonb(files),
                        Jsonb({"signature": self.signature} if self.signature and role == "USER" else {}),
                    ),
                )
            self.touch(db, invalidate=bool(correction))
        # 提交成功后才把与历史消息相同的产物引用交给即时回复和 SSE。
        if refs and artifacts is not None:
            artifacts.append({"learning_artifacts": refs})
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

    def recent_comparison(self, video, before=None):
        """仅上一轮请求为有效比较时允许隐式继承，按用户提交顺序而非后台完成顺序。单片历史和长期向量的精确范围不变。"""
        with connection() as db:
            return db.execute(
                """WITH recent AS (
                    SELECT turn_id FROM messages
                    WHERE conversation_id=%s AND role='USER' AND turn_id IS NOT NULL
                      AND (%s::timestamptz IS NULL OR created_at<%s)
                    ORDER BY created_at DESC,id DESC LIMIT 1
                )
                SELECT a.turn_id,q.content,a.scope,a.evidence,a.artifacts->0->'comparison'
                FROM recent r JOIN messages q ON q.turn_id=r.turn_id
                JOIN messages a ON a.conversation_id=q.conversation_id AND a.turn_id=q.turn_id
                WHERE q.conversation_id=%s AND q.role='USER' AND NOT q.invalidated AND q.status='COMPLETED'
                  AND a.role='ASSISTANT' AND a.status='COMPLETED' AND NOT a.invalidated
                  AND (%s::timestamptz IS NULL OR a.created_at<%s)
                  AND cardinality(a.scope)>1 AND %s=ANY(a.scope)
                ORDER BY a.created_at DESC LIMIT 1""",
                (self.session, before, before, self.session, before, before, video),
            ).fetchone()

    def history_text(self, position, role, before=None):
        """按提问时间定位原始轮次。排除上传回执、系统摘要和当前尚未写入的问题。"""
        if not position or role not in ("USER", "ASSISTANT"):
            return None
        direction = "ASC" if position > 0 else "DESC"
        with connection() as db:
            row = db.execute(
                f"""SELECT m.content FROM messages q JOIN messages m
                    ON m.conversation_id=q.conversation_id AND m.turn_id=q.turn_id
                    WHERE q.conversation_id=%s AND q.role='USER' AND m.role=%s
                    AND NOT EXISTS (SELECT FROM jsonb_array_elements(q.artifacts) a WHERE a ? 'upload')
                    AND (%s::timestamptz IS NULL OR (q.created_at<%s AND m.created_at<%s))
                    ORDER BY q.created_at {direction},q.id {direction} LIMIT 1 OFFSET %s""",
                (self.session, role, before, before, before, abs(position)-1),
            ).fetchone()
        return row[0] if row else None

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
