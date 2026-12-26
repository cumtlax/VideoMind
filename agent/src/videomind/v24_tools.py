"""仅在当前会话和当前任务内取证。模型不能指定来源路径或输出路径。"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from langchain_core.tools import tool

from videomind.generation.demo import generate_demo
from videomind.generation.overview import summarize
from videomind.rag.hybrid import search
from videomind.storage.v24_repositories import (
    SegmentRepository,
    TaskRepository,
    VideoRepository,
)
from videomind.utils.text import simplified
from videomind.video.media import Cue, extract, stamp
from videomind.video.online import OnlineVideo
from videomind.workflow.coverage import require
from videomind.workflow.tasks import submit


def progress(row):
    intervals = []
    for start, end in row.coverage:
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
    coverage = "、".join(f"{stamp(a / 1000)}–{stamp(b / 1000)}" for a, b in intervals)
    total = row.total_parts or "?"
    stage = f" {row.current_stage}" if row.current_stage and row.current_stage != row.status else ""
    duration = stamp(row.duration_ms / 1000) if row.duration_ms else "时长待探测"
    if not row.duration_ms and row.status == "READY":
        duration = "原片时长未知，仅标明已有资料范围"
    error = f" | {row.error_message}" if row.error_message else ""
    return (
        f"{row.title} | {duration} | {row.status}{stage} "
        f"{row.completed_parts}/{total} 段 | 可查 {coverage or '暂无'}{error}"
    )


@dataclass
class V24ToolContext:
    conversation_id: UUID
    current_video_id: UUID | None = None
    output_dir: Path = Path("outputs")
    vision: bool = False
    trace: bool = False
    source: str | None = None
    question: str = ""
    model: object = None
    seen: dict = field(default_factory=dict)
    refs: dict = field(default_factory=dict)
    images: list = field(default_factory=list)
    files: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    frames_left: int = 4
    opened: str = ""
    operation: str = ""
    touched: set = field(default_factory=set)
    pinned: dict | None = None
    resume_hint: str = ""
    requested_range: tuple[int, int] | None = None

    def check_target(self, row):
        if self.pinned is not None and self.pinned.get(str(row.id)) != str(row.task_id):
            raise ValueError("自动续答不能访问其他任务")
        return row

    def partial_label(self):
        partial = [progress(row) for row in self.videos() if row.id in self.touched and row.status != "READY"]
        return "【仅依据已解析资料】" + "；".join(partial) + "\n" if partial else ""

    def scope(self):
        return sorted(self.touched or ({self.current_video_id} if self.current_video_id else set()))

    def videos(self):
        return TaskRepository().videos_for_conversation(self.conversation_id)

    def select(self, key=""):
        rows = self.videos()
        if not key:
            key = str(self.current_video_id or "")
        if key.isdecimal() and len(key) <= 8 and 1 <= int(key) <= len(rows):
            return self.check_target(rows[int(key) - 1])
        matches = [row for row in rows if str(row.id) == key or row.title == key]
        if len(matches) != 1:
            raise ValueError("请从本会话视频列表中选择唯一编号")
        return self.check_target(matches[0])

    def listing(self):
        return (
            "\n".join(
                f"{'*' if row.id == self.current_video_id else ' '} {n}. {progress(row)} | video_id={row.id}"
                for n, row in enumerate(self.videos(), 1)
            )
            or "当前会话还没有视频。"
        )

    def record(self, row, key, kind, start, end, segment_id=None):
        self.refs[key] = {
            "video_id": str(row.id),
            "task_id": str(row.task_id),
            "type": kind,
            "start_ms": start,
            "end_ms": end,
            "segment_id": str(segment_id) if segment_id else None,
        }

    def read(self, row, query="", start_ms=0, end_ms=None, segment_type=""):
        if segment_type not in {"", "SUBTITLE", "ASR", "OCR", "FRAME_DESCRIPTION", "VIDEO_METADATA"}:
            raise ValueError("资料类型无效。读取字幕可省略 segment_type")
        if row.status != "READY":
            row = self.select(str(row.id))
        self.touched.add(row.id)
        if self.requested_range:
            a, b = self.requested_range
            start_ms = max(a, start_ms)
            end_ms = min(b, end_ms if end_ms is not None else b)
        if segment_type != "VIDEO_METADATA":
            if end_ms is not None or start_ms:
                require(row, "range", start_ms, end_ms if end_ms is not None else start_ms + 1)
            else:
                require(row, "any")
        limit = 8 if query else 40
        hits = SegmentRepository().evidence(
            self.conversation_id,
            row.task_id,
            query="",
            start_ms=start_ms,
            end_ms=end_ms,
            segment_type=segment_type,
            limit=None if query else limit + 1,
        )
        lines = [f"视频 {row.id} | {progress(row)}"]
        if query:
            result = search(hits, query, trace=self.trace)
            hits = result.hits
            lines.append(result.status)
        for sid, kind, start, end, content in hits[:limit]:
            key = f"S{len(self.seen) + 1:04}"
            self.seen[key] = Cue(key, start / 1000, end / 1000, simplified(content[:1200]))
            self.record(row, key, kind, start, end, sid)
            lines.extend([f"{kind} segment_id={sid}", self.seen[key].render()])
        if not hits:
            lines.append("没有匹配的已解析资料。")
        if len(hits) > limit:
            lines.append("仅显示部分片段，请缩小时间范围。")
        return "\n".join(lines)


def build_tools(ctx: V24ToolContext):
    @tool
    def load_video(
        action: Literal["open", "list", "switch", "status"] = "list", video_id: str = "", finish: bool = False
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
        ctx.touched.update(row.id for row in targets)
        return "\n".join(ctx.read(row, query.strip(), start_ms, end_ms, segment_type) for row in targets)

    @tool
    def get_video_content(
        video_id: str = "", start_ms: int = 0, end_ms: int | None = None, segment_type: str = ""
    ) -> str:
        """读取指定区间已解析原文及时间。资料类型可选 SUBTITLE、ASR、OCR、FRAME_DESCRIPTION、VIDEO_METADATA。"""
        row = ctx.select(video_id)
        if segment_type == "VIDEO_METADATA":
            return f"{row.source_type} | " + ctx.read(row, "", start_ms, end_ms, segment_type)
        return ctx.read(row, "", start_ms, end_ms, segment_type)

    @tool
    def get_frames(timestamps: list[float], video_id: str = "") -> str:
        """按原片秒数抽取画面发给视觉模型。需 --vision 授权，每轮最多四帧。"""
        if not ctx.vision:
            raise ValueError("未授权查看画面，需要 --vision 和支持图片的模型")
        row = ctx.select(video_id)
        times = list(dict.fromkeys(timestamps))
        if not times or len(times) > ctx.frames_left:
            raise ValueError(f"本轮还可抽取 {ctx.frames_left} 帧")
        if any(
            not math.isfinite(t) or t < 0 or (row.duration_ms and t * 1000 >= row.duration_ms) for t in times
        ):
            raise ValueError("抽帧时间无效")
        if ctx.requested_range and any(
            not ctx.requested_range[0] <= t * 1000 < ctx.requested_range[1] for t in times
        ):
            raise ValueError("超出原问题的时间范围")
        require(row, "range", int(min(times) * 1000), int(max(times) * 1000) + 1)
        ctx.touched.add(row.id)
        video = VideoRepository().get(row.id)
        ctx.frames_left -= len(times)
        if video.source_type == "ONLINE":
            images = OnlineVideo(video.source).frames(times)
        else:
            images = {t: extract(Path(video.media_path), t) for t in times}
        labels = []
        for t, data in images.items():
            key = f"F{len(ctx.seen) + 1}"
            label = f"{key} 视频 {row.id} 采样位置 {stamp(t)}"
            ctx.seen[key] = t
            ctx.record(row, key, "FRAME", round(t * 1000), round(t * 1000))
            labels.append(label)
            url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
            ctx.images.extend(
                [{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": url}}]
            )
        return "\n".join(labels) or "未获取到画面"

    @tool
    def create_output(
        type: Literal["summary", "note", "demo"],
        video_id: str = "",
        title: str = "",
        content: str = "",
        partial: bool = False,
    ) -> str:
        """summary 自动遍历全片并汇总，partial 仅用于明确要求总结已解析部分。note 写 Markdown 笔记，demo 生成交互 HTML。"""
        row = ctx.select(video_id)
        ctx.touched.add(row.id)
        if ctx.requested_range and type != "note":
            raise ValueError("区间问题请读取指定区间原文进行回答")
        require(row, "any" if partial or type == "note" else "full")
        if type == "note":
            refs = [key for key, r in ctx.refs.items() if r["task_id"] == str(row.task_id)]
            if not refs or not content.strip():
                raise ValueError("先读取该视频资料，再提供笔记正文")
            folder = ctx.output_dir / "notes"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"note-{uuid4().hex}.md"
            marks = "、".join(stamp(ctx.refs[k]["start_ms"] / 1000) for k in refs)
            path.write_text(
                simplified(f"# {title or row.title}\n\n{content}\n\n来源 {row.title} · {marks}\n"),
                encoding="utf-8",
            )
        else:
            if row.status != "READY" and not partial:
                return f"全片资料尚未就绪。{progress(row)}"
            records = [
                r
                for r in SegmentRepository().evidence(ctx.conversation_id, row.task_id)
                if r[1] in ("ASR", "SUBTITLE")
            ]
            cues = [
                Cue(f"S{i:04}", a / 1000, b / 1000, text) for i, (_, _, a, b, text) in enumerate(records, 1)
            ]
            if not cues:
                return "暂无可用字幕或转写，无法生成。"
            if type == "summary":
                summary = summarize(ctx.model, cues, ctx.question)
                body = summary.brief
                if row.status != "READY":
                    body = f"仅概括已解析部分。{progress(row)}\n{body}"
                ctx.summaries.append(f"{row.title}\n{body}")
                for claim in summary.claims:
                    for ref in claim["sources"]:
                        sid, kind, a, b, _ = records[int(ref["id"].split("-")[0][1:]) - 1]
                        ctx.record(row, f"R{len(ctx.refs) + 1}", kind, a, b, sid)
                return ctx.summaries[-1]
            path = generate_demo(
                ctx.question, model=ctx.model, cues=cues, output_dir=ctx.output_dir / "demos"
            )
        ctx.files.append(path.resolve())
        return f"已生成 {type} 文件，程序会显示实际路径。"

    return [load_video, search_video, get_video_content, get_frames, create_output]
