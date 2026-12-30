"""Web 身份和会话权限。所有操作都从认证后的用户 ID 出发。"""

from datetime import datetime
from uuid import UUID, uuid4

from psycopg.rows import dict_row

from videomind.storage.cleanup import delete_conversation
from videomind.storage.database import connection
from videomind.storage.repositories import TaskRepository


def register(username: str, password_hash: str):
    user_id = uuid4()
    with connection() as db, db.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            """INSERT INTO users(id,external_key,username,password_hash) VALUES(%s,%s,%s,%s)
               ON CONFLICT(username) DO NOTHING RETURNING id,username""",
            (user_id, "web:" + str(user_id), username, password_hash),
        ).fetchone()


def credentials(username: str):
    with connection() as db:
        return db.execute(
            "SELECT id,password_hash FROM users WHERE username=%s AND password_hash IS NOT NULL",
            (username,),
        ).fetchone()


def web_user(user_id: UUID):
    with connection() as db, db.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT id,username FROM users WHERE id=%s AND username IS NOT NULL AND password_hash IS NOT NULL",
            (user_id,),
        ).fetchone()


class Workspace:
    """单个 Web 用户的会话视图。请求参数不能覆盖 owner。"""

    def __init__(self, owner: UUID):
        self.owner = owner

    def create(self, title: str):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """INSERT INTO conversations(id,user_id,title) VALUES(%s,%s,%s)
                   RETURNING id,title,created_at,updated_at""",
                (uuid4(), self.owner, title),
            ).fetchone()

    def conversations(self, limit: int, offset: int):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT id,title,created_at,updated_at FROM conversations
                   WHERE user_id=%s ORDER BY updated_at DESC,id DESC LIMIT %s OFFSET %s""",
                (self.owner, limit, offset),
            ).fetchall()

    def get(self, conversation_id: UUID):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                "SELECT id,title,created_at,updated_at FROM conversations WHERE user_id=%s AND id=%s",
                (self.owner, conversation_id),
            ).fetchone()

    def rename(self, conversation_id: UUID, title: str):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """UPDATE conversations SET title=%s,updated_at=clock_timestamp()
                   WHERE user_id=%s AND id=%s RETURNING id,title,created_at,updated_at""",
                (title, self.owner, conversation_id),
            ).fetchone()

    def delete(self, conversation_id: UUID) -> bool:
        return delete_conversation(self.owner, conversation_id)

    def messages(self, conversation_id: UUID, limit: int, offset: int):
        if not self.get(conversation_id):
            return None
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            rows = cur.execute(
                """SELECT m.id,m.turn_id,m.role,m.content,m.status,m.created_at,m.evidence,m.artifacts,
                          m.task_id, m.required_coverage->'tasks' AS targets,
                          m.required_coverage->>'trace_id' AS trace_id, t.status AS upload_status
                   FROM messages m JOIN conversations c ON c.id=m.conversation_id
                   LEFT JOIN video_tasks t ON t.id=m.task_id AND t.conversation_id=c.id
                   WHERE c.user_id=%(owner)s AND c.id=%(cid)s AND m.role IN ('USER','ASSISTANT')
                   UNION ALL
                   -- 旧版网页只登记任务。用原任务时间补显一次，避免回写历史和暴露本地路径。
                   SELECT t.id,t.id,'USER',CASE WHEN v.source_type='ONLINE' THEN v.source ELSE v.title END,
                          'COMPLETED',t.created_at,'[]'::jsonb,jsonb_build_array(jsonb_build_object('upload',v.source_type)),
                          t.id,NULL,replace(t.trace_id::text,'-',''),t.status
                   FROM video_tasks t JOIN conversations c ON c.id=t.conversation_id
                   JOIN videos v ON v.id=t.video_id AND v.owner_id=c.user_id
                   WHERE c.user_id=%(owner)s AND c.id=%(cid)s AND t.trace_id IS NOT NULL
                     AND NOT EXISTS (SELECT FROM messages x WHERE x.conversation_id=c.id AND x.task_id=t.id
                                     AND x.artifacts->0->>'upload' IS NOT NULL
                                     AND x.artifacts->0->>'trace_id'=replace(t.trace_id::text,'-',''))
                   ORDER BY created_at DESC,id DESC LIMIT %(limit)s OFFSET %(offset)s""",
                {"owner": self.owner, "cid": conversation_id, "limit": limit, "offset": offset},
            ).fetchall()
        return rows[::-1]

    def videos(self, conversation_id: UUID):
        if not self.get(conversation_id):
            return None
        return TaskRepository().videos_for_conversation(conversation_id, owner=self.owner)

    def media(self, conversation_id, video_id):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT v.source_type,v.media_path,v.source FROM videos v
                   JOIN video_tasks t ON t.video_id=v.id JOIN conversations c ON c.id=t.conversation_id
                   WHERE v.owner_id=%s AND c.user_id=%s AND c.id=%s AND v.id=%s LIMIT 1""",
                (self.owner, self.owner, conversation_id, video_id),
            ).fetchone()

    def owns_conversation(self, conversation_id: UUID) -> bool:
        return self.get(conversation_id) is not None

    def video_task(self, video_id: UUID, task_id: UUID | None = None):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT v.id AS video_id,v.source_type,v.title,
                          v.duration_ms,t.id AS task_id,t.status,t.current_stage,t.total_parts,
                          t.completed_parts,t.error_message,t.created_at,t.updated_at,
                          CASE WHEN t.started_at IS NULL THEN NULL WHEN t.finished_at IS NOT NULL THEN round(extract(epoch FROM (t.finished_at-t.started_at))*1000)::bigint WHEN t.status='PAUSED' THEN round(extract(epoch FROM (t.updated_at-t.started_at))*1000)::bigint ELSE NULL END AS parse_ms
                   FROM videos v JOIN video_tasks t ON t.video_id=v.id
                   JOIN conversations c ON c.id=t.conversation_id
                   WHERE v.id=%s AND c.user_id=%s AND v.owner_id=%s
                   AND (%s::uuid IS NULL OR t.id=%s)
                   ORDER BY t.created_at DESC,t.id DESC LIMIT 1""",
                (video_id, self.owner, self.owner, task_id, task_id),
            ).fetchone()

    def user_videos(self, limit: int, offset: int):
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """WITH latest AS (
                       SELECT DISTINCT ON (v.id) v.id AS video_id,v.title,v.source_type,
                              v.duration_ms,t.id AS task_id,t.status,t.current_stage,
                              t.total_parts,t.completed_parts,t.error_message,t.created_at,t.updated_at,
                              CASE WHEN t.started_at IS NULL THEN NULL WHEN t.finished_at IS NOT NULL THEN round(extract(epoch FROM (t.finished_at-t.started_at))*1000)::bigint WHEN t.status='PAUSED' THEN round(extract(epoch FROM (t.updated_at-t.started_at))*1000)::bigint ELSE NULL END AS parse_ms
                       FROM videos v JOIN video_tasks t ON t.video_id=v.id
                       JOIN conversations c ON c.id=t.conversation_id
                       WHERE v.owner_id=%s AND c.user_id=%s
                       ORDER BY v.id,t.created_at DESC,t.id DESC
                   ) SELECT * FROM latest ORDER BY updated_at DESC,video_id DESC LIMIT %s OFFSET %s""",
                (self.owner, self.owner, limit, offset),
            ).fetchall()

    def cancel_video(self, video_id: UUID, task_id: UUID) -> bool:
        with connection() as db:
            updated = db.execute(
                """UPDATE video_tasks t SET status='CANCELLED',current_stage='CANCELLED',
                          updated_at=now(),finished_at=now()
                   FROM videos v, conversations c
                   WHERE t.id=%s AND t.video_id=%s AND v.id=t.video_id AND c.id=t.conversation_id
                     AND v.owner_id=%s AND c.user_id=%s
                     AND t.status IN ('PENDING','RETRYING','PARTIAL','PAUSED')""",
                (task_id, video_id, self.owner, self.owner),
            )
            return updated.rowcount == 1

    def pause_video(self, video_id: UUID, task_id: UUID) -> bool:
        with connection() as db:
            updated = db.execute(
                """UPDATE video_tasks t SET status='PAUSED', current_stage='PAUSED',
                          updated_at=now()
                   FROM videos v, conversations c
                   WHERE t.id=%s AND t.video_id=%s AND v.id=t.video_id AND c.id=t.conversation_id
                     AND v.owner_id=%s AND c.user_id=%s
                     AND t.status IN ('PENDING','PROCESSING','PARTIAL','RETRYING')""",
                (task_id, video_id, self.owner, self.owner),
            )
            return updated.rowcount == 1

    def resume_video(self, video_id: UUID, task_id: UUID) -> bool:
        with connection() as db:
            updated = db.execute(
                """UPDATE video_tasks t SET status='PENDING', current_stage='PREPARING',
                          delivery_state='PENDING', next_retry_at=NULL, error_message=NULL,
                          updated_at=now()
                   FROM videos v, conversations c
                   WHERE t.id=%s AND t.video_id=%s AND v.id=t.video_id AND c.id=t.conversation_id
                     AND v.owner_id=%s AND c.user_id=%s
                     AND t.status='PAUSED'""",
                (task_id, video_id, self.owner, self.owner),
            )
            return updated.rowcount == 1

    def event_messages(self, conversation_id: UUID, after: datetime, after_id: UUID):
        """返回游标之后的消息事件，调用方必须已经通过用户 ID 验证会话。"""
        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute(
                """SELECT m.id,m.turn_id,m.role,m.content,m.status,m.reply_error,
                          m.evidence,m.artifacts,m.updated_at
                   FROM messages m JOIN conversations c ON c.id=m.conversation_id
                   WHERE c.user_id=%s AND c.id=%s AND m.role IN ('USER','ASSISTANT')
                     AND (m.updated_at,m.id)>(%s,%s)
                   ORDER BY m.updated_at,m.id LIMIT 100""",
                (self.owner, conversation_id, after, after_id),
            ).fetchall()
