"""按视频所有者轮转投递。发布期间只持有数据库中的短期占位，不占用连接。"""

from videomind.config import setting
from videomind.storage.database import connection


def eligible(db, limit, owner=None):
    # 同一 Web 账户共享额度。无 owner 的 CLI 任务按任务自身分组。
    scope = "AND coalesce(v.owner_id,t.id)=%(owner)s" if owner else ""
    return db.execute(
        f"""
        WITH active AS (
          SELECT t.id,t.generation,t.created_at,coalesce(v.owner_id,t.id) owner,
            (t.status IN ('PROCESSING','PARTIAL') OR t.delivery_state='CONFIRMED'
             OR (t.delivery_state='SENDING' AND t.updated_at > now()-interval '60 seconds')) AS busy
          FROM video_tasks t JOIN videos v ON t.video_id=v.id
          WHERE t.status IN ('PENDING','RETRYING','PROCESSING','PARTIAL')
            AND (t.next_retry_at IS NULL OR t.next_retry_at<=now()) {scope}
        ), ranked AS (
          SELECT *,count(*) FILTER (WHERE busy) OVER (PARTITION BY owner) AS used,
            row_number() OVER (PARTITION BY owner,busy ORDER BY created_at,id) AS position
          FROM active
        )
        SELECT id,generation FROM ranked WHERE NOT busy AND used+position<=%(capacity)s
        ORDER BY position,created_at,id LIMIT %(limit)s
        """,
        {
            "owner": owner,
            "capacity": setting("USER_ACTIVE_TASKS", 1, 1),
            "limit": limit,
        },
    ).fetchall()


def reserve(task_id, generation):
    with connection() as db, db.transaction():
        row = db.execute(
            """SELECT coalesce(v.owner_id,t.id) FROM video_tasks t JOIN videos v ON t.video_id=v.id
               WHERE t.id=%s AND t.generation=%s""",
            (task_id, generation),
        ).fetchone()
        if not row:
            return False
        # API 直投和 Worker 补发必须在同一把锁内重新检查可用名额。
        db.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 5001))", (str(row[0]),)
        )
        if (task_id, generation) not in eligible(db, None, row[0]):
            return False
        return bool(
            db.execute(
                """UPDATE video_tasks SET delivery_state='SENDING',updated_at=now()
               WHERE id=%s AND generation=%s AND status IN ('PENDING','RETRYING')
                 AND delivery_state<>'CONFIRMED'""",
                (task_id, generation),
            ).rowcount
        )


def finish(task_id, generation, confirmed):
    with connection() as db:
        db.execute(
            """UPDATE video_tasks SET delivery_state=%s,updated_at=now()
               WHERE id=%s AND generation=%s AND delivery_state='SENDING'""",
            ("CONFIRMED" if confirmed else "PENDING", task_id, generation),
        )
