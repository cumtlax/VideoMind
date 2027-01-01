"""学习产物存储：算法案例、演示版本与学习笔记。

所有写入都通过调用方事务内的 ``persist`` 完成，避免前台保存、续答回写与
消息写入之间出现孤儿产物或半成品。改例修订单独走事务外计算 + 行锁写入。
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from videomind.storage.database import connection


class ArtifactMissing(LookupError):
    """会话/版本/笔记不存在或无权访问（统一 404）。"""


class ArtifactConflict(ValueError):
    """版本冲突或请求编号复用冲突（409）。"""


class ArtifactInvalid(ValueError):
    """输入不合法（422/400）。"""


def _as_uuid(value, label="标识"):
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        raise ArtifactInvalid(f"{label}格式无效") from None


def _ref(kind, identifier, revision, title, source_label, video_id=None):
    return {
        "type": kind,
        "id": str(identifier),
        "revision": int(revision),
        "title": title,
        "source_label": source_label,
        "video_id": str(video_id) if video_id else None,
    }


def _insert_example(db, conversation_id, example, *, algorithm, variant, video_id=None, task_id=None):
    example_id = _as_uuid(example.get("id") or uuid4(), "案例标识")
    db.execute(
        """INSERT INTO algorithm_examples(id,conversation_id,video_id,task_id,algorithm,variant,
               language,input_data,code,code_status,field_sources)
           VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (
            example_id,
            conversation_id,
            _as_uuid(video_id) if video_id else None,
            _as_uuid(task_id) if task_id else None,
            algorithm,
            variant,
            example.get("language") or "python",
            Jsonb(example.get("input_data") or {}),
            example.get("code"),
            example.get("code_status") or "template",
            Jsonb(example.get("field_sources") or {}),
        ),
    )
    return example_id


def _first_visualization(db, conversation_id, turn_id, slot, draft):
    existing = db.execute(
        """SELECT visualization_id,revision,title,source_label FROM visualizations
           WHERE conversation_id=%s AND turn_id=%s AND artifact_slot=%s AND revision=1""",
        (conversation_id, turn_id, slot),
    ).fetchone()
    if existing:
        return _ref("visualization", existing[0], existing[1], existing[2], existing[3], draft.get("video_id"))
    trace = draft.get("trace")
    if not isinstance(trace, dict) or not isinstance(trace.get("frames"), list):
        raise ArtifactInvalid("演示草稿缺少轨迹")
    spec = trace.get("spec") or draft.get("spec")
    code = trace.get("code") or draft.get("code")
    if not isinstance(spec, dict) or not isinstance(code, dict):
        raise ArtifactInvalid("演示草稿缺少输入或代码快照")
    algorithm = spec.get("algorithm") or trace.get("algorithm")
    variant = spec.get("variant") or trace.get("variant")
    if not algorithm or not variant:
        raise ArtifactInvalid("演示草稿缺少算法变体")
    visualization_id = _as_uuid(draft.get("id") or uuid4(), "演示标识")
    example_id = None
    if draft.get("example"):
        example = draft["example"]
        example_id = _insert_example(
            db,
            conversation_id,
            example,
            algorithm=algorithm,
            variant=variant,
            video_id=example.get("video_id") or draft.get("video_id"),
            task_id=example.get("task_id") or draft.get("task_id"),
        )
    title = draft.get("title") or f"{algorithm}.{variant}"
    label = draft.get("source_label")
    request_id = str(draft.get("request_id") or turn_id)
    db.execute(
        """INSERT INTO visualizations(visualization_id,revision,conversation_id,example_id,turn_id,
               artifact_slot,request_id,base_revision,title,source_label,source_refs,spec,
               engine_version,code,trace,result,total_steps)
           VALUES(%s,1,%s,%s,%s,%s,%s,NULL,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (
            visualization_id,
            conversation_id,
            example_id,
            turn_id,
            slot,
            request_id,
            title,
            label,
            Jsonb(draft.get("source_refs") or []),
            Jsonb(spec),
            str(trace.get("engine_version") or "1.0"),
            Jsonb(code),
            Jsonb(trace),
            Jsonb(trace.get("result")),
            int(trace.get("total_steps") or max(0, len(trace.get("frames") or []) - 1)),
        ),
    )
    return _ref("visualization", visualization_id, 1, title, label, draft.get("video_id"))


def _first_note(db, conversation_id, turn_id, slot, draft):
    existing = db.execute(
        """SELECT id,version,title,source_label FROM learning_notes
           WHERE conversation_id=%s AND turn_id=%s AND artifact_slot=%s""",
        (conversation_id, turn_id, slot),
    ).fetchone()
    if existing:
        return _ref("note", existing[0], existing[1], existing[2], existing[3], draft.get("video_id"))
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
    return _ref("note", note_id, 1, title, label, draft.get("video_id"))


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
    db.execute("DELETE FROM algorithm_examples WHERE conversation_id=%s", (conversation_id,))


def _detail(visualization_id, rows, selected):
    catalog = [
        {
            "revision": row[0],
            "created_at": row[1].isoformat() if isinstance(row[1], datetime) else None,
            "title": row[2],
            "source_label": row[3],
        }
        for row in rows
    ]
    latest = rows[-1][0]
    chosen = rows[-1] if selected is None else next((row for row in rows if row[0] == selected), None)
    if chosen is None:
        raise ArtifactMissing("未找到指定的演示版本")
    revision, created, title, label, refs, trace, request_id, base, conversation_id = chosen
    detail = dict(trace or {})
    detail.update(
        {
            "visualization_id": str(visualization_id),
            "revision": revision,
            "latest_revision": latest,
            "revisions": catalog,
            "title": title,
            "source_label": label,
            "source_refs": refs or [],
            "created_at": created.isoformat() if isinstance(created, datetime) else None,
            "request_id": request_id,
            "base_revision": base,
            "conversation_id": str(conversation_id),
        }
    )
    return detail


def visualization_detail(visualization_id, revision=None, owner=None):
    visualization_id = _as_uuid(visualization_id, "演示标识")
    if revision is not None and (type(revision) is not int or revision < 1):
        raise ArtifactInvalid("版本号需为正整数")
    with connection() as db:
        rows = _load_rows(db, visualization_id, revision, owner)
    if not rows:
        raise ArtifactMissing("演示不存在")
    return _detail(visualization_id, rows, revision)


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


def create_revision(visualization_id, base_revision, payload, request_id, owner=None):
    """在最新版本上创建改例修订。纯计算不调用模型，旧基线或请求冲突返回 409。"""
    from videomind.algorithms import DemoInputError, DemoLimitError, run_demo

    visualization_id = _as_uuid(visualization_id, "演示标识")
    if type(base_revision) is not int or base_revision < 1:
        raise ArtifactInvalid("base_revision 需为正整数")
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
        raise ArtifactInvalid("request_id 需为 1–128 个字符")
    with connection() as db:
        base = db.execute(
            """SELECT v.conversation_id,v.spec FROM visualizations v
               JOIN conversations c ON c.id=v.conversation_id
               WHERE v.visualization_id=%s AND v.revision=1
                 AND (%s::uuid IS NULL OR c.user_id=%s)""",
            (visualization_id, owner, owner),
        ).fetchone()
    if not base:
        raise ArtifactMissing("演示不存在")
    conversation_id, spec = base
    algorithm, variant = spec.get("algorithm"), spec.get("variant")
    if not algorithm or not variant:
        raise ArtifactInvalid("演示版本缺少算法变体")
    try:
        trace = run_demo(algorithm, variant, payload)
    except DemoInputError as exc:
        raise ArtifactInvalid(str(exc)) from None
    except DemoLimitError as exc:
        raise ArtifactInvalid(str(exc)) from None
    trace_dict = trace.model_dump(mode="json")
    new_input = trace_dict["spec"]["input"]
    label = "自定义案例 · 模板演示"

    def replay_result(db, row):
        revision, row_base, row_spec = row
        same_input = (row_spec or {}).get("input") == new_input
        if row_base == base_revision and same_input:
            rows = _load_rows(db, visualization_id, revision)
            return _detail(visualization_id, rows, revision)
        raise ArtifactConflict("请求编号已用于其他改例请求")

    try:
        with connection() as db, db.transaction():
            locked = db.execute(
                "SELECT revision FROM visualizations WHERE visualization_id=%s AND revision=1 FOR UPDATE",
                (visualization_id,),
            ).fetchone()
            if not locked:
                raise ArtifactMissing("演示不存在")
            existing = db.execute(
                """SELECT revision,base_revision,spec FROM visualizations
                   WHERE conversation_id=%s AND visualization_id=%s AND request_id=%s""",
                (conversation_id, visualization_id, request_id),
            ).fetchone()
            if existing:
                return replay_result(db, existing)
            latest = db.execute(
                "SELECT max(revision) FROM visualizations WHERE visualization_id=%s",
                (visualization_id,),
            ).fetchone()[0]
            if latest != base_revision:
                raise ArtifactConflict("演示版本已更新，请刷新后在最新版本上重新改例")
            revision = latest + 1
            example_id = _insert_example(
                db,
                conversation_id,
                {
                    "input_data": {"input": new_input},
                    "code": trace_dict["code"]["text"],
                    "code_status": "template",
                    "field_sources": {"input": "user"},
                },
                algorithm=algorithm,
                variant=variant,
            )
            db.execute(
                """INSERT INTO visualizations(visualization_id,revision,conversation_id,example_id,
                       turn_id,artifact_slot,request_id,base_revision,title,source_label,source_refs,
                       spec,engine_version,code,trace,result,total_steps)
                   SELECT %s,%s,conversation_id,%s,NULL,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s
                   FROM visualizations WHERE visualization_id=%s AND revision=1""",
                (
                    visualization_id,
                    revision,
                    example_id,
                    "demo",
                    request_id,
                    base_revision,
                    trace_dict.get("algorithm", algorithm) + " · " + trace_dict.get("variant", variant),
                    label,
                    Jsonb([{"source": "user", "base_revision": base_revision}]),
                    Jsonb(trace_dict["spec"]),
                    trace_dict.get("engine_version", "1.0"),
                    Jsonb(trace_dict["code"]),
                    Jsonb(trace_dict),
                    Jsonb(trace_dict.get("result")),
                    int(trace_dict.get("total_steps", 0)),
                    visualization_id,
                ),
            )
            rows = _load_rows(db, visualization_id, revision)
            return _detail(visualization_id, rows, revision)
    except psycopg.errors.UniqueViolation:
        with connection() as db:
            existing = db.execute(
                """SELECT revision,base_revision,spec FROM visualizations
                   WHERE conversation_id=%s AND visualization_id=%s AND request_id=%s""",
                (conversation_id, visualization_id, request_id),
            ).fetchone()
            if not existing:
                raise ArtifactConflict("改例请求发生并发冲突，请重试") from None
            return replay_result(db, existing)


def _load_rows(db, visualization_id, revision, owner=None):
    # 目录只取轻量字段。单条查询的一致性快照避免并发改例时目录与详情错位。
    return db.execute(
        """SELECT v.revision,v.created_at,v.title,v.source_label,
                  d.source_refs,d.trace,d.request_id,d.base_revision,v.conversation_id
           FROM visualizations v JOIN conversations c ON c.id=v.conversation_id
           LEFT JOIN visualizations d ON d.visualization_id=v.visualization_id
             AND d.revision=v.revision AND d.revision=coalesce(%s,
               (SELECT max(revision) FROM visualizations WHERE visualization_id=%s))
           WHERE v.visualization_id=%s AND (%s::uuid IS NULL OR c.user_id=%s)
           ORDER BY v.revision""",
        (revision, visualization_id, visualization_id, owner, owner),
    ).fetchall()

def drafts_from_artifacts(artifacts):
    """从消息 artifacts 中取出学习产物引用列表。"""
    refs = []
    for item in artifacts or ():
        if isinstance(item, dict) and isinstance(item.get("learning_artifacts"), list):
            refs.extend(item["learning_artifacts"])
    return refs
