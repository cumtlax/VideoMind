"""演示执行状态读取、控制定位指令与学习笔记结构化。"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

CONTROL_HINT = re.compile(r"(回到|定位|跳到|跳转|前往|移回|移到|去第|回看第|回到第|定位到)")
NOTE_MAX_CHARS = 20000


def _format_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, list):
        return "[" + ", ".join(
            "true" if item is True else "false" if item is False else str(item) for item in value
        ) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _frame_summary(frame: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    line_id = frame.get("line_id")
    code = trace.get("code") or {}
    lines = code.get("lines") or {}
    line_number = lines.get(line_id) if line_id else None
    text_lines = str(code.get("text") or "").splitlines()
    code_line = None
    if isinstance(line_number, int) and 1 <= line_number <= len(text_lines):
        code_line = text_lines[line_number - 1].strip()
    return {
        "step": frame.get("index"),
        "event": frame.get("event"),
        "line_id": line_id,
        "line_number": line_number,
        "code_line": code_line,
        "description": frame.get("description") or "",
        "variables": frame.get("variables") or {},
        "stack": frame.get("stack") or [],
        "active_node": frame.get("active_node"),
        "result_count": frame.get("result_count", 0),
        "operands": frame.get("operands"),
    }


def execution_state(trace: dict[str, Any], step: int) -> dict[str, Any]:
    """只读读取指定步骤（执行后）与逻辑前驱的差异。"""
    frames = trace.get("frames") or []
    total = max(0, len(frames) - 1)
    if type(step) is not int or not 0 <= step <= total:
        raise ValueError(f"步骤需要是 0 到 {total} 之间的整数")
    frame = frames[step]
    current = _frame_summary(frame, trace)
    state: dict[str, Any] = {
        "step": step,
        "total_steps": total,
        "is_initial": step == 0,
        "previous": None,
        "changes": [],
        **current,
    }
    if step > 0:
        before = frames[step - 1]
        state["previous"] = {
            "step": before.get("index"),
            "event": before.get("event"),
            "variables": before.get("variables") or {},
        }
        changes = []
        before_vars = before.get("variables") or {}
        after_vars = frame.get("variables") or {}
        for name, value in after_vars.items():
            old = before_vars.get(name)
            if _format_value(old) != _format_value(value):
                changes.append(
                    {"name": name, "before": _format_value(old), "after": _format_value(value)}
                )
        state["changes"] = changes
    return state


def _resolve_trace(ctx, visualization_id: str = "", revision: int | None = None) -> dict[str, Any]:
    """解析本轮可用演示版本：优先本轮草稿，其次引用上下文，再按权限读取已保存版本。"""
    drafts = [item for item in getattr(ctx, "learning_drafts", []) if item.get("type") == "visualization"]
    context = getattr(ctx, "visualization_context", None) or {}
    frozen = context.get("visualization_id")
    if frozen and visualization_id and visualization_id != frozen:
        raise ValueError("演示与当前引用不一致，请重新选择")
    if drafts and (not visualization_id or visualization_id == drafts[0].get("id")) and (
        not frozen or (frozen == drafts[0].get("id") and context.get("revision") == 1)
    ):
        draft = drafts[0]
        return {
            "visualization_id": draft.get("id"),
            "revision": 1,
            "trace": draft["trace"],
            "conversation_id": str(ctx.conversation_id),
        }
    target_id = visualization_id or frozen
    if not target_id:
        raise ValueError("本轮没有可用的演示版本，请先生成演示或指定 visualization_id")
    if revision is None:
        revision = context.get("revision")
    from videomind.storage.learning import visualization_detail

    detail = ctx.validated_trace
    if not detail or detail.get("visualization_id") != str(target_id) or detail.get("revision") != revision:
        try:
            detail = visualization_detail(target_id, revision)
        except LookupError:
            raise ValueError("演示不存在或无权访问") from None
    if detail.get("conversation_id") != str(ctx.conversation_id):
        raise ValueError("演示不存在或不属于当前会话")
    ctx.validated_trace = detail
    return {
        "visualization_id": str(detail.get("visualization_id") or target_id),
        "revision": int(detail.get("revision") or 1),
        "trace": detail,
        "conversation_id": detail.get("conversation_id"),
    }


def read_state(ctx, step: int | None = None, visualization_id: str = "") -> str:
    context = getattr(ctx, "visualization_context", None) or {}
    resolved = _resolve_trace(ctx, visualization_id)
    if step is None:
        step = context.get("step", 0)
    state = execution_state(resolved["trace"], step)
    state["visualization_id"] = resolved["visualization_id"]
    state["revision"] = resolved["revision"]
    return json.dumps(state, ensure_ascii=False)


def control_command(ctx, event: str, occurrence: int = 1, visualization_id: str = "") -> str:
    question = getattr(ctx, "question", "") or ""
    if not CONTROL_HINT.search(question):
        return json.dumps(
            {"status": "ignored", "message": "当前问题不是明确的演示定位请求，不生成控制指令。"},
            ensure_ascii=False,
        )
    event = (event or "").strip()
    if type(occurrence) is not int or occurrence < 1:
        raise ValueError("occurrence 需为从 1 开始的正整数")
    resolved = _resolve_trace(ctx, visualization_id)
    trace = resolved["trace"]
    frames = trace.get("frames") or []
    available = sorted({str(frame.get("event")) for frame in frames})
    if event not in available:
        return json.dumps(
            {
                "status": "not_found",
                "message": f"演示里没有「{event}」事件，无法定位。可定位事件："
                + "、".join(available),
            },
            ensure_ascii=False,
        )
    seen = 0
    target = -1
    for frame in frames:
        if frame.get("event") == event:
            seen += 1
            if seen == occurrence:
                target = int(frame.get("index", -1))
                break
    if target < 0:
        total = sum(1 for frame in frames if frame.get("event") == event)
        return json.dumps(
            {
                "status": "not_found",
                "message": f"演示里只有 {total} 次「{event}」事件，没有第 {occurrence} 次，未确认位置。",
            },
            ensure_ascii=False,
        )
    command = {
        "type": "locate",
        "command_id": str(uuid.uuid4()),
        "visualization_id": resolved["visualization_id"],
        "revision": resolved["revision"],
        "step": target,
        "event": event,
        "occurrence": occurrence,
    }
    ctx.visualization_commands.append(command)
    return json.dumps(
        {
            "status": "ok",
            "command_id": command["command_id"],
            "step": target,
            "event": event,
            "occurrence": occurrence,
            "visualization_id": command["visualization_id"],
            "revision": command["revision"],
            "message": "定位指令随本轮最终回答交付，由页面按当前状态决定是否自动执行。",
        },
        ensure_ascii=False,
    )


def create_note_draft(
    ctx,
    *,
    title: str = "",
    content: str = "",
    video_id: str = "",
) -> dict[str, Any]:
    if not isinstance(content, str) or not content.strip():
        raise ValueError("笔记正文不能为空，请提供完整的 Markdown 笔记")
    text = content.strip()
    if len(text) > NOTE_MAX_CHARS:
        raise ValueError(f"笔记正文不能超过 {NOTE_MAX_CHARS} 个字符")
    existing = next((item for item in ctx.learning_drafts if item.get("type") == "note"), None)
    if existing:
        return {"duplicate": True, "title": existing.get("title"), "note": "本轮已生成笔记，不要重复创建。"}
    references: list[dict[str, Any]] = []
    drafts = [item for item in ctx.learning_drafts if item.get("type") == "visualization"]
    if drafts:
        references.append(
            {"type": "visualization", "visualization_id": drafts[0].get("id"), "revision": 1}
        )
    elif ctx.visualization_context:
        ref = ctx.visualization_context
        references.append({"type": "visualization", "visualization_id": ref["visualization_id"],
                           "revision": ref["revision"], "step": ref["step"]})
    candidates = list(getattr(ctx, "learning_candidates", {}).values())
    if drafts and drafts[0].get("source_refs"):
        references.extend({**ref, "type": "video"} for ref in drafts[0]["source_refs"])
    elif candidates:
        for source in candidates[-1].get("sources", []):
            references.append(
                {
                    "type": "video",
                    "video_id": candidates[-1].get("video_id"),
                    "start_ms": source.get("start_ms"),
                    "end_ms": source.get("end_ms"),
                    "segment_id": source.get("segment_id"),
                    "task_id": candidates[-1].get("task_id"),
                    "source_type": source.get("type"),
                }
            )
    elif ctx.current_video_id:
        row_id = str(ctx.current_video_id)
        if video_id:
            try:
                row_id = str(ctx.select(video_id).id)
            except (ValueError, KeyError):
                row_id = str(ctx.current_video_id)
        for key, ref in ctx.refs.items():
            if (ref["video_id"] == row_id and key in ctx.seen and
                    (ctx.visible is None or key in ctx.visible) and ref["type"] in {"ASR","SUBTITLE","FRAME","OCR"}):
                ctx.output_keys.add(key)
                references.append({**ref, "source_type": ref["type"], "type": "video"})
        if not any(item["type"] == "video" for item in references):
            references.append({"type": "video", "video_id": row_id, "start_ms": None, "end_ms": None})
    label = None
    if drafts:
        label = drafts[0].get("source_label")
    note_title = (title or "").strip()[:120] or "学习笔记"
    note_video = None
    if drafts:
        note_video = drafts[0].get("video_id")
    elif candidates:
        note_video = candidates[-1].get("video_id")
    elif ctx.current_video_id:
        note_video = str(ctx.current_video_id)
    draft = {
        "type": "note",
        "slot": "note",
        "title": note_title,
        "content": text,
        "references": references,
        "source_label": label,
        "video_id": note_video,
    }
    ctx.learning_drafts.append(draft)
    return {
        "status": "created",
        "title": note_title,
        "source_label": label,
        "references": len(references),
        "note": "笔记会随回答显示为卡片，可打开或导出 Markdown。",
    }


__all__ = ["CONTROL_HINT", "control_command", "create_note_draft", "execution_state", "read_state"]
