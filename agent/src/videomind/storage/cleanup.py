"""删除 Web 会话。先原子提交关系数据和清理清单，再处理可重试的磁盘操作。"""

import logging
import re
from contextlib import ExitStack
from pathlib import Path
from uuid import UUID

from filelock import Timeout
from psycopg.types.json import Jsonb
from psycopg_pool import PoolTimeout

from videomind.config import upload_dir
from videomind.storage import cache
from videomind.storage.database import DatabaseError, connection

LOG = logging.getLogger(__name__)
NOTE_DIR = Path("outputs/notes")
UPLOAD = re.compile(
    r"(?:[0-9a-f]{64}|[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}|\.upload-[a-z0-9_]{8})\.(?:mp4|mkv|webm|avi|mov|m4v|mts|ts)"
)
NOTE = re.compile(r"note-[0-9a-f]{32}\.md")


def _unlink(raw, root, pattern):
    """仅接受受管目录直属、符合生成规则的普通文件。"""
    path = Path(raw)
    if not pattern.fullmatch(path.name) or not cache.safe(path):
        return
    if not cache.safe(root) or path.parent.absolute() != root.absolute():
        return
    if path.is_file() and path.resolve().parent == root.resolve():
        path.unlink(missing_ok=True)


def delete_conversation(owner: UUID, cid: UUID) -> bool:
    with (
        cache.lock(f"chat-{cid}", 0),
        cache.lock(f"reply-{cid}", 0),
        connection() as db,
        db.transaction(),
    ):
        if not db.execute(
            "SELECT id FROM conversations WHERE user_id=%s AND id=%s FOR UPDATE",
            (owner, cid),
        ).fetchone():
            return False
        # 与注册操作锁定相同的视频行，多个视频按固定顺序取锁。
        videos = db.execute(
            """SELECT id,source,source_type,media_path FROM videos
               WHERE owner_id=%s AND id IN (SELECT video_id FROM video_tasks WHERE conversation_id=%s)
               ORDER BY id FOR UPDATE""",
            (owner, cid),
        ).fetchall()
        notes = [
            row[0]
            for row in db.execute(
                """SELECT DISTINCT a->>'file' FROM messages m, jsonb_array_elements(m.artifacts) a
               WHERE m.conversation_id=%s AND m.role='ASSISTANT' AND a ? 'file'""",
                (cid,),
            )
            if row[0] and NOTE.fullmatch(Path(row[0]).name)
        ]
        tasks = [
            r[0]
            for r in db.execute(
                "SELECT id FROM video_tasks WHERE conversation_id=%s ORDER BY id FOR UPDATE",
                (cid,),
            )
        ]
        if tasks:
            # part_id 的外键是 SET NULL。先锁住分段并删除其片段，避免共享视频残留孤立向量。
            db.execute(
                "SELECT id FROM video_parts WHERE task_id=ANY(%s) FOR UPDATE", (tasks,)
            )
            db.execute(
                """DELETE FROM video_segments s USING video_parts p
                          WHERE s.part_id=p.id AND p.task_id=ANY(%s)""",
                (tasks,),
            )
            db.execute("DELETE FROM video_tasks WHERE id=ANY(%s)", (tasks,))
        db.execute("DELETE FROM conversations WHERE id=%s AND user_id=%s", (cid, owner))
        orphaned = []
        for vid, source, kind, media in videos:
            deleted = db.execute(
                """DELETE FROM videos v WHERE v.id=%s AND v.owner_id=%s
                   AND NOT EXISTS (SELECT FROM video_tasks WHERE video_id=v.id AND conversation_id IS NOT NULL)
                   AND NOT EXISTS (SELECT FROM conversations WHERE current_video_id=v.id)
                   AND NOT EXISTS (SELECT FROM messages WHERE video_id=v.id OR v.id=ANY(scope))
                   RETURNING id""",
                (vid, owner),
            ).fetchone()
            if deleted:
                orphaned.append(
                    {"id": str(vid), "source": source, "kind": kind, "media": media}
                )
        if notes or orphaned:
            payload = {
                "notes": notes,
                "videos": orphaned,
                "tasks": list(map(str, tasks)),
            }
            db.execute(
                "INSERT INTO file_cleanup(conversation_id,owner_id,payload) VALUES(%s,%s,%s)",
                (cid, owner, Jsonb(payload)),
            )
    if notes or orphaned:
        drain_cleanup(cid)
    return True


def _remove_files(db, owner, payload):
    # 不跟随消息中的任意路径；仍由其他消息引用的文件也必须保留。
    for raw in payload["notes"]:
        if not db.execute(
            "SELECT 1 FROM messages WHERE artifacts @> %s LIMIT 1",
            (Jsonb([{"file": raw}]),),
        ).fetchone():
            _unlink(raw, NOTE_DIR, NOTE)
    with ExitStack() as locks:
        for task in payload["tasks"]:
            locks.enter_context(cache.lock(f"task-{UUID(task)}", 0))
        locks.enter_context(cache.lock(f"uploads-{owner}", 0))
        for item in payload["videos"]:
            vid, source = UUID(item["id"]), item["source"]
            # 同一链接的缓存跨账号共享；重试期间还可能重新上传同一份文件。
            shared = db.execute(
                "SELECT 1 FROM videos WHERE source=%s OR media_path=%s LIMIT 1",
                (source, source),
            ).fetchone()
            keys = {cache.digest(str(vid))}
            if not shared:
                keys.update(cache.keys_for(vid, source, item["kind"]))
            cache.purge_keys(keys)
            if not shared and item["kind"] == "LOCAL" and source == item["media"]:
                _unlink(source, upload_dir(), UPLOAD)


def drain_cleanup(cid=None):
    """即时清理与 Worker 共享出口。数据库提交失败时任务保留，重复执行安全。"""
    try:
        with connection() as db, db.transaction():
            jobs = db.execute(
                """SELECT conversation_id,owner_id,payload FROM file_cleanup
                   WHERE (conversation_id=%s OR (%s::uuid IS NULL AND retry_at<=now()))
                   ORDER BY retry_at LIMIT 10 FOR UPDATE SKIP LOCKED""",
                (cid, cid),
            ).fetchall()
            for key, owner, payload in jobs:
                try:
                    _remove_files(db, owner, payload)
                except (OSError, ValueError, Timeout) as exc:
                    if isinstance(exc, DatabaseError):
                        raise
                    LOG.warning("会话 %s 文件清理待重试（%s）", key, type(exc).__name__)
                    db.execute(
                        "UPDATE file_cleanup SET retry_at=now()+interval '30 seconds' WHERE conversation_id=%s",
                        (key,),
                    )
                else:
                    db.execute(
                        "DELETE FROM file_cleanup WHERE conversation_id=%s", (key,)
                    )
    except (DatabaseError, PoolTimeout):
        LOG.warning("暂时无法处理待清理文件，稍后重试")
