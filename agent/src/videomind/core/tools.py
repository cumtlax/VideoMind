"""仅在当前会话和当前任务内取证。模型不能指定来源路径或输出路径。"""

from __future__ import annotations

from concurrent.futures import Future
from threading import Lock
from typing import Literal

from langchain_core.tools import tool

from videomind.context.session import (
    ToolContext,
    VideoNotice,
    duration_answer,
    duration_difference,
    duration_extremes,
    public_progress,
)
from videomind.core.constraints import OutputLimits
from videomind.generation.overview import (
    SummaryValidationError,
    recover_summary,
    reviewed_summary,
    summary_history,
)
from videomind.generation.visualization import Visualization, prepare_visualization
from videomind.runtime.model import MeteredModel
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.utils import english
from videomind.video.media import Cue
from videomind.workflow.analyzer import ScreenText, frame_evidence
from videomind.workflow.tasks import submit


class FrameMemo:
    """同轮相同任务和时间只提取一次。并发请求只等待已有作业，失败可重试。"""

    def __init__(self, *, toolbar=False):
        self.toolbar = toolbar
        self.lock = Lock()
        self.jobs = {}

    def completed(self, row):
        with self.lock:
            return {
                t for (vid, task, t), job in self.jobs.items()
                if (vid, task) == (row.id, row.task_id) and job.done() and job.result()
            }

    def read(self, row, times):
        fresh = []
        jobs = {}
        with self.lock:
            for t in times:
                key = (row.id, row.task_id, t)
                if key not in self.jobs:
                    self.jobs[key] = Future()
                    fresh.append(t)
                jobs[t] = self.jobs[key]
        if fresh:
            try:
                frames = frame_evidence(row, fresh, toolbar=True) if self.toolbar else frame_evidence(row, fresh)
                for t, text in frames:
                    if t in fresh and not jobs[t].done():
                        jobs[t].set_result(text)
            finally:
                with self.lock:
                    for t in fresh:
                        if not jobs[t].done():
                            self.jobs.pop((row.id, row.task_id, t))
                            jobs[t].set_result(None)
        return [(t, job.result()) for t, job in jobs.items() if job.result()]


def build_tools(ctx: ToolContext):
    @tool
    def load_video(
        action: Literal["open", "list", "switch", "status", "duration"] = "list",
        video_id: str = "",
        finish: bool = False,
        seconds: float | None = None,
        compare_to: str = "",
    ) -> str:
        """打开本轮用户给定来源、列出视频、切换或查询。video_id 可填编号、UUID 或唯一标题。只问会话视频清单、数量、已解析哪些视频时用 list 且 finish=true。只要求切换或查进度也设 finish=true。
        duration 查时长，用 video_id 和 compare_to 指定两段视频直接计算时长差，video_id="all" 查全部并计算最长与最短差值，seconds 指定要检查是否越界的时间点（秒）。"""
        if action == "duration":
            ctx.operation = _duration(ctx, video_id, compare_to, seconds)
            return ctx.operation
        if action == "list":
            ctx.operation = ctx.video_list_answer()
            return ctx.operation
        if action == "open":
            if not ctx.source:
                raise ValueError("仅能打开本轮用户提供的来源")
            if ctx.opened:
                return ctx.opened
            ctx.current_video_id, ctx.opened = submit(ctx.conversation_id, ctx.source)
            row = ctx.select()
            return f"{ctx.opened}。{public_progress(row)}"
        row = ctx.select(video_id)
        if action == "switch":
            if ctx.pinned is not None:
                raise ValueError("续答不能切换用户的当前视频")
            if not ctx.subtask:
                TaskRepository().select_video(ctx.conversation_id, row.id)
            ctx.current_video_id = row.id
            ctx.operation = f"已切换到 {row.title}。"
        else:
            ctx.operation = public_progress(row)
        return ctx.operation

    @tool
    def search_video(
        query: str,
        video_ids: list[str] | None = None,
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
        locate: bool = False,
    ) -> str:
        """逐视频混合检索，可选毫秒区间和资料类型。video_ids 用会话编号字符串，省略为当前视频。查起点用 locate=true，query 合并同片各主题，按时间返回字幕。"""
        if not query.strip():
            raise ValueError("需要非空关键词")
        targets = [ctx.select(key) for key in dict.fromkeys(video_ids or [""])]
        return ctx.read_many(targets, query.strip(), start_ms, end_ms, segment_type, locate=locate)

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
    def get_frames(timestamps: list[float], video_id: str = "", neighbors: bool = False) -> str:
        """按原片秒数抽取画面发给视觉模型。同屏多目标或转场可用 neighbors=true 自动补相邻帧。单帧优先取指定时间。"""
        row = ctx.select(video_id)
        times = ctx.prepare_frames(row, timestamps, neighbors=neighbors)
        ctx.touched.add(row.id)
        ctx.frames_left -= len(set(times) - ctx.completed_frames(row))
        details = []
        observations = ctx.frame_memo.read(row, times) if ctx.frame_memo else frame_evidence(row, times)
        observations = list(observations)
        for t, text in observations:
            only_text = isinstance(text, ScreenText)
            ref = f"S{len(ctx.seen) + 1:04}" if only_text else f"F{len(ctx.seen) + 1}"
            ctx.seen[ref] = Cue(ref, t, t, text)
            ctx.record(row, ref, "OCR" if only_text else "FRAME", round(t * 1000), round(t * 1000))
            if only_text:
                details.append("画面描述不可用，仅识别到屏幕文字。只能引用以下 OCR 文字，不推断动作和外观。")
            details.extend([f"视频 {row.id}", ctx.seen[ref].render()])
        if not details:
            raise VideoNotice("未取得指定时间的画面，请检查视频来源或更换时间点。")
        if len(observations) < len(times):
            details.append("部分采样未返回。仅描述成功获取的时刻，不推断其余时刻。")
        return "\n".join(details)

    @tool
    def create_output(
        type: Literal["summary"] = "summary",
        video_id: str = "",
        partial: bool = False,
        compact: bool = False,
        focus: str = "",
    ) -> str:
        """summary 自动读取全片字幕、转写及无人声区间的画面资料，按用户的范围、格式和引用要求汇总并复核。多视频分别概括时 focus 仅填当前视频的主题或格式要求，不能重复其他视频的问题。无需提前读取字幕。要求一句话、限定字数或仅正文时 compact=true，隐藏标题和时间点。partial 仅用于明确要求总结已解析部分。"""
        return _summarize(ctx, video_id, partial, compact, focus)

    @tool
    def create_visualization(
        spec: Visualization, video_id: str = "", source_ids: list[str] | None = None
    ) -> str:
        """生成聊天内可播放的示意动画。spec 给出 kind、title，以及以下对应输入。
        sliding_window 求和至少为 target 的最短正整数子数组，binary_search 查升序数组，均传 values 和 target。
        bubble_sort 升序冒泡只传 values。数组最多10个小整数。其他流程用 flow，传 steps 数组，每步含 label 和 detail。
        结合视频时先取证，提供 video_id 和本轮来源 source_ids，如 ["S0001"]。独立示例省略二者。不要输出代码。"""
        return prepare_visualization(ctx, spec, video_id, source_ids or [])

    return [load_video, search_video, get_video_content, get_frames, create_output, create_visualization]


def _duration(ctx, video_id, compare_to, seconds):
    rows = ctx.videos() if video_id == "all" else [ctx.select(video_id)]
    if compare_to and video_id != "all":
        rows.append(ctx.select(compare_to))
    if not rows:
        return ctx.video_list_answer()
    en = english(ctx.question)
    lines = [duration_answer(ctx.check_target(row), seconds, en=en) for row in rows]
    if seconds is None and len(rows) == 2:
        delta = duration_difference(*rows, en=en)
        if compare_to:
            return delta
        lines.append(delta)
    elif seconds is None and len(rows) > 2:
        lines.append(duration_extremes(rows, en=en))
    return "\n".join(filter(None, lines))


def _summarize(ctx, video_id, partial, compact, focus):
    row = ctx.select(video_id)
    ctx.touched.add(row.id)
    ctx.prepare_output(row, partial)
    records = SegmentRepository().transcript(ctx.conversation_id, row.task_id, include_visual=True)
    if not records:
        return "暂无可用字幕、转写或画面资料，无法生成。"
    labels = {"FRAME_DESCRIPTION": "【画面推断】", "OCR": "【画面文字】"}
    cues = [
        Cue(f"S{i:04}", a / 1000, b / 1000, labels.get(kind, "") + text)
        for i, (_, kind, a, b, text) in enumerate(records, 1)
    ]
    request = ctx.question
    limits = OutputLimits.read(request)
    if limits.points or limits.items:
        compact = False
    elif limits.single or limits.chars:
        compact = True
    if ctx.summary_slots:
        # 子任务只接收本片资料和本片约束，跨片顺序与标题由调用方统一编排。
        request = (
            "Summarize only this video in English. Do not discuss other videos or available sources."
            if english(ctx.question)
            else "只概括当前这部视频的核心内容。直接给出内容，不要讨论资料数量、其他视频或视频编号。"
        )
        if compact:
            request += (
                " Only state the main topic in one short sentence, at most 30 words."
                if english(ctx.question)
                else "用一句不超过60字的话只概括本片主线，省略所有数字、广告、背景及次要细节。选取能直接证明主线的不同阶段的资料。"
            )
        if focus.strip():
            request += " " + focus.strip()[:250]
    try:
        summary = reviewed_summary(
            ctx.model,
            cues,
            request,
            video_id=row.id if isinstance(ctx.model, MeteredModel) else None,
            scope=(str(ctx.conversation_id), str(row.task_id), row.status),
            history=summary_history(ctx.visible_turns, row, ctx.question) if not ctx.summary_slots else (),
        )
    except SummaryValidationError:
        if not isinstance(ctx.model, MeteredModel) or ctx.model.remaining < 2:
            raise
        if ctx.summary_slots and compact:
            summary = reviewed_summary(ctx.model, cues, (
                "State the single central topic in one sentence. Cite only direct evidence."
                if english(ctx.question) else
                "仅用一个短句点明全片讨论的核心问题。只返回一条结论，引用直接说明该主题的原句，不扩展任何细节。"
            ))
        elif ctx.pinned and not ctx.summary_slots and not ctx.subtask:
            summary = recover_summary(ctx.model, cues, request)
        else:
            raise
    if ctx.summary_slots and not summary.claims:
        raise SummaryValidationError("本片缺少可核实的来源")
    if ctx.select(str(row.id)).task_id != row.task_id:
        raise ValueError("总结期间视频任务已变更，请重试")
    return ctx.record_summary(row, summary, records, compact=compact)
