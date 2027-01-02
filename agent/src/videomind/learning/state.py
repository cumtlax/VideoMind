"""演示执行状态读取、控制定位指令与学习笔记结构化。"""

from __future__ import annotations

import json
import uuid
from typing import Any

from videomind.utils import strip_references

NOTE_MAX_CHARS = 20000


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _graph_summary(graph: dict[str, Any], limit: int = 6) -> dict[str, Any]:
    """只提供当前节点、相邻边与指针；不改变模型给出的状态。"""
    nodes, edges = graph["nodes"], graph["edges"]
    labels = {n["id"]: n["label"] for n in nodes}
    focus = [n for n in nodes if n.get("state") in ("active", "error")][:limit]
    if not focus:
        focus = [n for n in nodes if n.get("state") == "waiting"][:2]
    ids = {n["id"] for n in focus}
    active = [e for e in edges if e["from"] in ids or e["to"] in ids or e.get("state") in ("active", "error")][:limit]
    nearby = {e[k] for e in active for k in ("from", "to")} - ids
    summary = dict(layout=graph["layout"], nodes=len(nodes), edges=active, edge_count=len(edges), focus=focus)
    if not nodes:
        summary["empty"] = True
    if nearby:
        summary["related"] = [n for n in nodes if n["id"] in nearby][:limit]
    if graph.get("pointers"):
        summary["pointers"] = [dict(p, label=labels[p["node"]]) for p in graph["pointers"]]
    return summary


def _frame_summary(frame: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    line_id = frame.get("line_id")
    code = trace.get("code") or {}
    lines = code.get("lines") or {}
    line_number = lines.get(line_id) if line_id else None
    text_lines = str(code.get("text") or "").splitlines()
    code_line = None
    if isinstance(line_number, int) and 1 <= line_number <= len(text_lines):
        code_line = text_lines[line_number - 1].strip()
    summary = {
        "step": frame.get("index"),
        "event": frame.get("event"),
        "line_id": line_id,
        "line_number": line_number,
        "code_line": code_line,
        "description": frame.get("description") or "",
        "variables": frame.get("variables") or {},
        **{k: frame[k] for k in ("values", "rows", "pointers", "highlight", "region", "visual") if frame.get(k)},
    }
    if frame.get("graph"):
        summary["graph"] = _graph_summary(frame["graph"])
    if frame.get("stack"):
        stack = frame["stack"]
        summary["stack"] = stack[-4:]
        summary["stack_depth"] = frame.get("stack_depth", len(stack))
    return summary


def execution_state(trace: dict[str, Any], step: int) -> dict[str, Any]:
    """只读读取指定步骤（执行后）与逻辑前驱的差异。"""
    frames = trace.get("frames") or []
    total = max(0, len(frames) - 1)
    if type(step) is not int or not 0 <= step <= total:
        raise ValueError(f"步骤需要是 0 到 {total} 之间的整数")
    frame = frames[step]
    current = _frame_summary(frame, trace)
    state = dict(current, total_steps=total, is_initial=step == 0, previous=None, changes=[])
    if step:
        before = frames[step-1]
        prior = before.get("variables") or {}
        state["previous"] = dict(step=step-1, event=before.get("event"), variables=prior)
        if before.get("values"):
            state["previous"]["values"] = before["values"]
        for name, value in current["variables"].items():
            old, new = _format_value(prior.get(name)), _format_value(value)
            if old != new:
                state["changes"].append(dict(name=name, before=old, after=new))
    return state


def _resolve_trace(ctx, visualization_id: str = "") -> dict[str, Any]:
    """解析本轮可用演示：优先本轮草稿，其次引用上下文，再按权限读取已保存演示。"""
    draft = next((d for d in ctx.learning_drafts if d["type"] == "visualization"), None)
    context = ctx.visualization_context or {}
    frozen = context.get("visualization_id")
    if frozen and visualization_id and visualization_id != frozen:
        raise ValueError("演示与当前引用不一致，请重新选择")
    target = visualization_id or frozen or (draft and draft.get("id"))
    if not target:
        raise ValueError("本轮没有可用的演示，请先生成演示或指定 visualization_id")
    if draft and draft.get("id") == target:
        detail = draft["trace"]
    else:
        from videomind.storage.learning import visualization_detail
        detail = ctx.validated_trace
        if not detail or detail.get("visualization_id") != str(target) or detail.get("example") != context.get("example"):
            try:
                detail = visualization_detail(target, conversation_id=ctx.conversation_id, example=context.get("example"))
            except LookupError:
                raise ValueError("演示不存在或无权访问") from None
        if detail.get("conversation_id") != str(ctx.conversation_id):
            raise ValueError("演示不存在或不属于当前会话")
        ctx.validated_trace = detail
    methods = [detail, *detail.get("alternatives", [])]
    n = context.get("method", 0)
    if type(n) is not int or not 0 <= n < len(methods):
        raise ValueError("所选解法不存在")
    return dict(visualization_id=str(target), example=detail.get("example"), trace=methods[n])


def read_state(ctx, step: int | None = None, visualization_id: str = "") -> str:
    context = getattr(ctx, "visualization_context", None) or {}
    resolved = _resolve_trace(ctx, visualization_id)
    trace = resolved["trace"]
    state = execution_state(trace, context.get("step", 0) if step is None else step)
    if step is None and getattr(ctx, "allow_locate", False):
        state["timeline"] = [[f["index"], f["event"], f["description"][:60]] for f in trace["frames"]]
    state["visualization_id"] = resolved["visualization_id"]
    spec = resolved["trace"].get("spec", {})
    state["input"] = spec.get("input")
    state["method"] = spec.get("name") or spec.get("approach")
    return json.dumps(state, ensure_ascii=False)


def control_command(ctx, step: int, visualization_id: str = "") -> str:
    if not ctx.allow_locate:
        return json.dumps({"status": "ignored", "message": "用户未要求跳转。"}, ensure_ascii=False)
    resolved = _resolve_trace(ctx, visualization_id)
    frames = resolved["trace"]["frames"]
    if type(step) is not int or not 0 <= step < len(frames):
        raise ValueError(f"演示步骤必须在 0 到 {len(frames)-1} 之间")
    command = dict(type="locate", command_id=str(uuid.uuid4()), step=step,
                   visualization_id=resolved["visualization_id"], example=resolved["example"],
                   method=(ctx.visualization_context or {}).get("method", 0))
    ctx.visualization_commands.append(command)
    return json.dumps({"status": "ok", **command, "description": frames[step]["description"]}, ensure_ascii=False)


def create_note_draft(
    ctx,
    *,
    title: str = "",
    content: str = "",
    video_id: str = "",
) -> dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("笔记正文不能为空，请提供完整的 Markdown 笔记")
    text = strip_references(content.strip()).strip()
    if not text:
        raise ValueError("笔记正文不能为空，请提供完整的 Markdown 笔记")
    if len(text) > NOTE_MAX_CHARS:
        raise ValueError(f"笔记正文不能超过 {NOTE_MAX_CHARS} 个字符")
    existing = next((item for item in ctx.learning_drafts if item.get("type") == "note"), None)
    if existing:
        return {"duplicate": True, "title": existing.get("title"), "note": "本轮已生成笔记，不要重复创建。"}
    references: list[dict[str, Any]] = []
    drafts = [item for item in ctx.learning_drafts if item.get("type") == "visualization"]
    if drafts:
        references.append(
            {"type": "visualization", "visualization_id": drafts[0].get("id")}
        )
    elif ctx.visualization_context:
        ref = ctx.visualization_context
        references.append({"type": "visualization", "visualization_id": ref["visualization_id"],
                           "example": ref.get("example"), "step": ref["step"], "method": ref.get("method", 0)})
    note_video = None
    if drafts and drafts[0].get("source_refs"):
        references.extend({**ref, "type": "video"} for ref in drafts[0]["source_refs"])
    elif ctx.current_video_id:
        row = ctx.select(video_id) if video_id else None
        row_id = str(row.id if row else ctx.requested_video or ctx.current_video_id)
        note_video = row_id
        for key, ref in ctx.refs.items():
            if (ref["video_id"] == row_id and key in ctx.seen and
                    (ctx.visible is None or key in ctx.visible) and ref["type"] in {"ASR","SUBTITLE","FRAME","OCR"}):
                ctx.output_keys.add(key)
                references.append({**ref, "source_type": ref["type"], "type": "video"})
        if not any(item["type"] == "video" for item in references):
            references.append({"type": "video", "video_id": row_id, "start_ms": None, "end_ms": None})
    label = drafts[0].get("source_label") if drafts else None
    note_title = (title or "").strip()[:120] or "学习笔记"
    draft = dict(type="note", slot="note", title=note_title, content=text, references=references,
                 source_label=label, video_id=drafts[0].get("video_id") if drafts else note_video)
    ctx.learning_drafts.append(draft)
    return {
        "status": "created",
        "title": note_title,
        "source_label": label,
        "references": len(references),
        "note": "笔记会随回答显示为卡片，可打开或导出 Markdown。",
    }


__all__ = ["control_command", "create_note_draft", "execution_state", "read_state"]
