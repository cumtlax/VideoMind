"""仅在当前会话和当前任务内取证。模型不能指定来源路径或输出路径。"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

from videomind.context.session import ToolContext, progress
from videomind.core.runtime import MeteredModel
from videomind.generation.demo import generate_demo
from videomind.generation.overview import reviewed_summary, write_note
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.video.media import Cue
from videomind.workflow.analyzer import frame_evidence
from videomind.workflow.tasks import submit


def build_tools(ctx: ToolContext):
    @tool
    def load_video(
        action: Literal["open", "list", "switch", "status"] = "list",
        video_id: str = "",
        finish: bool = False,
    ) -> str:
        """打开本轮用户给定来源、列出视频、切换或查询。video_id 可填编号、UUID 或唯一标题。只要求切换或查进度时设 finish=true。"""
        if action == "list":
            ctx.operation = ctx.listing()
            return ctx.operation
        if action == "open":
            if not ctx.source:
                raise ValueError("仅能打开本轮用户提供的来源")
            if ctx.opened:
                return ctx.opened
            ctx.current_video_id, ctx.opened = submit(ctx.conversation_id, ctx.source)
            row = ctx.select()
            return f"{ctx.opened} | {progress(row)} | video_id={row.id} | task_id={row.task_id}"
        row = ctx.select(video_id)
        if action == "switch":
            if ctx.pinned is not None:
                raise ValueError("续答不能切换用户的当前视频")
            TaskRepository().select_video(ctx.conversation_id, row.id)
            ctx.current_video_id = row.id
            ctx.operation = f"已切换到 {row.title}。"
        else:
            ctx.operation = progress(row)
        return ctx.operation

    @tool
    def search_video(
        query: str,
        video_ids: list[str] | None = None,
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
    ) -> str:
        """按自然语言或关键词逐视频混合检索，可选毫秒区间和资料类型。video_ids 用会话编号字符串，省略为当前视频。"""
        if not query.strip():
            raise ValueError("需要非空关键词")
        targets = [ctx.select(key) for key in dict.fromkeys(video_ids or [""])]
        return ctx.read_many(targets, query.strip(), start_ms, end_ms, segment_type)

    @tool
    def get_video_content(
        video_id: str = "",
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
    ) -> str:
        """仅用于局部问答，读取指定区间原文和时间。全片概括直接调用 create_output。资料类型可选 SUBTITLE、ASR、OCR、FRAME_DESCRIPTION、VIDEO_METADATA。"""
        row = ctx.select(video_id)
        prefix = f"{row.source_type} | " if segment_type == "VIDEO_METADATA" else ""
        return prefix + ctx.read(row, "", start_ms, end_ms, segment_type)

    @tool
    def get_frames(timestamps: list[float], video_id: str = "") -> str:
        """按原片秒数抽取画面发给视觉模型。需 --vision 授权，每轮最多四帧。"""
        row = ctx.select(video_id)
        times = ctx.prepare_frames(row, timestamps)
        ctx.touched.add(row.id)
        ctx.frames_left -= len(times)
        details = []
        for t, text in frame_evidence(row, times):
            ref = f"F{len(ctx.seen) + 1}"
            ctx.seen[ref] = Cue(ref, t, t, text)
            ctx.record(row, ref, "FRAME", round(t * 1000), round(t * 1000))
            details.extend([f"视频 {row.id}", ctx.seen[ref].render()])
        return "\n".join(details) or "未获取到画面"

    @tool
    def create_output(
        type: Literal["summary", "note", "demo"],
        video_id: str = "",
        title: str = "",
        content: str = "",
        partial: bool = False,
    ) -> str:
        """summary 自动读取全片原始字幕，按用户的范围、格式和引用要求汇总并复核。无需提前读取字幕。partial 仅用于明确要求总结已解析部分。note 写 Markdown 笔记，demo 生成交互 HTML。"""
        row = ctx.select(video_id)
        ctx.touched.add(row.id)
        ctx.prepare_output(row, type, partial)
        if type == "note":
            refs = ctx.note_sources(row)
            path = write_note(
                ctx.model,
                ctx.question,
                ctx.output_dir / "notes",
                row.title,
                title,
                content,
                list(refs.values()),
            )
            ctx.output_keys.update(refs)
        else:
            records = SegmentRepository().transcript(ctx.conversation_id, row.task_id)
            if not records:
                return "暂无可用字幕或转写，无法生成。"
            cues = [
                Cue(f"S{i:04}", a / 1000, b / 1000, text) for i, (_, _, a, b, text) in enumerate(records, 1)
            ]
            if type == "summary":
                summary = reviewed_summary(
                    ctx.model,
                    cues,
                    ctx.question,
                    video_id=row.id if isinstance(ctx.model, MeteredModel) else None,
                    scope=(str(ctx.conversation_id), str(row.task_id), row.status),
                )
                if ctx.select(str(row.id)).task_id != row.task_id:
                    raise ValueError("总结期间视频任务已变更，请重试")
                return ctx.record_summary(row, summary, records)
            path = generate_demo(
                ctx.question,
                model=ctx.model,
                cues=cues,
                output_dir=ctx.output_dir / "demos",
            )
        ctx.files.append(path.resolve())
        return f"已生成 {type} 文件，程序会显示实际路径。"

    return [load_video, search_video, get_video_content, get_frames, create_output]
