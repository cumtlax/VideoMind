"""演示原例与学习笔记随消息保存。自定义输入仅在内存中运行。"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from videomind.learning.animation import ResultConflict, rerun
from videomind.learning.sandbox import MAX_INPUT
from videomind.storage.database import connection


class ArtifactMissing(LookupError):
    """会话/演示/笔记不存在或无权访问（统一 404）。"""


class ArtifactInvalid(ValueError):
    """输入不合法（422/400）。"""


def _as_uuid(value, label="标识"):
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        raise ArtifactInvalid(f"{label}格式无效") from None


def _ref(kind, identifier, title, source_label, video_id=None):
    return {
        "type": kind,
        "id": str(identifier),
        "title": title,
        "source_label": source_label,
        "video_id": str(video_id) if video_id else None,
    }


def _first_visualization(db, conversation_id, turn_id, slot, draft):
    existing = db.execute(
        """SELECT visualization_id,title,source_label FROM visualizations
           WHERE conversation_id=%s AND turn_id=%s AND artifact_slot=%s""",
        (conversation_id, turn_id, slot),
    ).fetchone()
    if existing:
        return _ref("visualization", *existing, draft.get("video_id"))
    trace = draft.get("trace")
    if not isinstance(trace, dict) or not isinstance(trace.get("frames"), list):
        raise ArtifactInvalid("演示草稿缺少轨迹")
    spec = trace.get("spec")
    code = trace.get("code")
    if not isinstance(spec, dict) or not isinstance(code, dict):
        raise ArtifactInvalid("演示草稿缺少输入或代码快照")
    algorithm = spec.get("algorithm")
    variant = spec.get("variant")
    if not algorithm or not variant:
        raise ArtifactInvalid("演示草稿缺少算法变体")
    visualization_id = _as_uuid(draft.get("id") or uuid4(), "演示标识")
    title = draft.get("title") or f"{algorithm}.{variant}"
    label = draft.get("source_label")
    if retry := draft.get("supplement"):
        # 原演示只追加已核验的新方法，保留原有下标和消息引用。
        updated = db.execute(
            """UPDATE visualizations SET trace=%s,source_refs=source_refs || %s
               WHERE visualization_id=%s AND conversation_id=%s
                 AND jsonb_array_length(trace->'spec'->'programs')=%s
                 AND (SELECT id FROM video_tasks WHERE conversation_id=%s AND video_id=%s
                      ORDER BY created_at DESC,id DESC LIMIT 1)=%s
               RETURNING title,source_label""",
            (Jsonb(trace), Jsonb(draft["source_refs"]), visualization_id, conversation_id,
             len(retry["completed"]), conversation_id, draft["video_id"], draft["task_id"])
        ).fetchone()
        if not updated:
            raise ArtifactInvalid("演示或任务已变化，请刷新后查看")
        return _ref("visualization", visualization_id, *updated, draft["video_id"])
    db.execute(
        """INSERT INTO visualizations(visualization_id,conversation_id,turn_id,
               artifact_slot,title,source_label,source_refs,trace)
           VALUES(%s,%s,%s,%s,%s,%s,%s,%s)""",
        (visualization_id, conversation_id, turn_id, slot, title, label,
         Jsonb(draft.get("source_refs") or []), Jsonb(trace)),
    )
    return _ref("visualization", visualization_id, title, label, draft.get("video_id"))


def _first_note(db, conversation_id, turn_id, slot, draft):
    existing = db.execute(
        """SELECT id,title,source_label FROM learning_notes
           WHERE conversation_id=%s AND turn_id=%s AND artifact_slot=%s""",
        (conversation_id, turn_id, slot),
    ).fetchone()
    if existing:
        return _ref("note", *existing, draft.get("video_id"))
    content = draft.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ArtifactInvalid("笔记草稿缺少正文")
    note_id = _as_uuid(draft.get("id") or uuid4(), "笔记标识")
    title = draft.get("title") or "学习笔记"
    label = draft.get("source_label")
    db.execute(
        """INSERT INTO learning_notes(id,conversation_id,turn_id,artifact_slot,title,content,
               references_json,version,source_label)
           VALUES(%s,%s,%s,%s,%s,%s,%s,1,%s)""",
        (
            note_id,
            conversation_id,
            turn_id,
            slot,
            title,
            content,
            Jsonb(draft.get("references") or []),
            label,
        ),
    )
    return _ref("note", note_id, title, label, draft.get("video_id"))


def persist(db, conversation_id, turn_id, drafts):
    """在调用方事务内写入学习产物，按 (会话, 轮次, 插槽) 去重并返回引用列表。"""
    refs = []
    for draft in drafts or ():
        if not isinstance(draft, dict):
            raise ArtifactInvalid("学习产物草稿格式无效")
        kind = draft.get("type")
        if kind == "visualization":
            slot = draft.get("slot") or "demo"
            refs.append(_first_visualization(db, conversation_id, turn_id, slot, draft))
        elif kind == "note":
            slot = draft.get("slot") or "note"
            refs.append(_first_note(db, conversation_id, turn_id, slot, draft))
        else:
            raise ArtifactInvalid("未知学习产物类型")
    return refs


def clear_for_conversation(db, conversation_id):
    """清空会话消息时在同一事务内清理其拥有的学习产物。"""
    db.execute("DELETE FROM learning_notes WHERE conversation_id=%s", (conversation_id,))
    db.execute("DELETE FROM visualizations WHERE conversation_id=%s", (conversation_id,))


def visualization_detail(visualization_id, *, owner=None, conversation_id=None, example=None):
    vid = _as_uuid(visualization_id, "演示标识")
    with connection() as db:
        row = db.execute(
            """SELECT v.conversation_id,v.created_at,v.title,v.source_label,v.source_refs,v.trace
               FROM visualizations v JOIN conversations c ON c.id=v.conversation_id
               WHERE v.visualization_id=%s AND (%s::uuid IS NULL OR c.user_id=%s)
                 AND (%s::uuid IS NULL OR v.conversation_id=%s)""",
            (vid, owner, owner, conversation_id, conversation_id),
        ).fetchone()
        problems = row[5]["spec"].get("problems") if row else None
        if problems:
            ids = db.execute(
                """SELECT trace->'spec'->'problems'->>'index', visualization_id
                   FROM visualizations WHERE conversation_id=%s AND trace->'spec'->'problems'->>'group'=%s
                   ORDER BY created_at""", (row[0], problems["group"])
            ).fetchall()
            problems["ids"] = {key: str(identifier) for key, identifier in ids}
    if not row:
        raise ArtifactMissing("演示不存在")
    cid, created, title, label, refs, detail = row
    spec = detail["spec"]
    pending = spec.get("pending_methods")
    if pending is None and problems:
        # 旧演示未保存失败项标识，仅提示补齐，由模型对照已完成代码判别缺项。
        count = len(problems["items"][problems["index"]].get("methods", []))
        if count > 1 + len(detail.get("alternatives", [])):
            pending = ["其余解法"]
    if example is not None:
        if not isinstance(example, str) or not example.strip() or len(example) > MAX_INPUT or "\x00" in example:
            raise ArtifactInvalid(f"案例输入应为 1–{MAX_INPUT} 个字符")
        payload = {"example": example}
        if not (programs := spec.get("programs")):
            raise ArtifactInvalid("该演示缺少可执行程序，请重新生成。")
        try:
            detail = rerun(title or spec["algorithm"], payload, programs)
        except ResultConflict as exc:
            raise ArtifactInvalid(str(exc)) from exc
        except (ValueError, OSError, RuntimeError) as exc:
            raise ArtifactInvalid("未能运行新用例，请检查格式、题目约束或缩小示例。") from exc
        label = "用户案例 · AI 动画"
        detail["example"] = example
    if problems:
        detail["spec"]["problems"] = problems
    if pending:
        detail["spec"]["pending_methods"] = pending
    detail["spec"].pop("programs", None)
    detail["spec"].pop("method_options", None)
    return dict(detail, visualization_id=str(vid), conversation_id=str(cid), title=title,
                source_label=label, source_refs=refs or [], created_at=created.isoformat())


def supplement_base(cid, identifier):
    with connection() as db:
        row = db.execute("SELECT trace,source_refs FROM visualizations WHERE conversation_id=%s AND visualization_id=%s",
                         (cid, identifier)).fetchone()
    if not row or not row[0]["spec"].get("programs"):
        raise ArtifactInvalid("原演示缺少可运行程序，请重新生成")
    return row


def note_detail(note_id, owner=None):
    note_id = _as_uuid(note_id, "笔记标识")
    with connection() as db:
        row = db.execute(
            """SELECT n.id,n.title,n.content,n.references_json,n.version,n.created_at,
                      n.source_label,n.turn_id
               FROM learning_notes n JOIN conversations c ON c.id=n.conversation_id
               WHERE n.id=%s AND (%s::uuid IS NULL OR c.user_id=%s)""",
            (note_id, owner, owner),
        ).fetchone()
    if not row:
        raise ArtifactMissing("笔记不存在")
    return {
        "id": str(row[0]),
        "title": row[1],
        "content": row[2],
        "references": row[3] or [],
        "version": row[4],
        "created_at": row[5].isoformat() if isinstance(row[5], datetime) else None,
        "source_label": row[6],
        "turn_id": str(row[7]) if row[7] else None,
    }


def drafts_from_artifacts(artifacts):
    """从消息 artifacts 中取出学习产物引用列表。"""
    refs = []
    for item in artifacts or ():
        if isinstance(item, dict) and isinstance(item.get("learning_artifacts"), list):
            refs.extend(item["learning_artifacts"])
    return refs
