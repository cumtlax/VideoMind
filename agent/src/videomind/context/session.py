"""本轮视频范围、待答需求、检索结果和证据归属。"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from videomind.core.planner import TurnInput

from videomind.rag.retrieval import with_neighbors
from videomind.rag.hybrid import search
from videomind.rag.tokenization import keywords
from videomind.rag.retrieval import excerpt
from videomind.runtime.observability import span
from videomind.runtime.telemetry import retrieval
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.utils import english
from videomind.video.media import Cue, stamp
from videomind.workflow.readiness import AwaitVideo, require_ready

def public_progress(row):
    labels = {"READY": "解析完成", "FAILED": "解析失败，请检查来源后重试",
              "CANCELLED": "解析已取消", "PAUSED": "解析已暂停", "RETRYING": "正在等待重试",
              "PENDING": "正在排队"}
    label = labels.get(row.status, "正在解析")
    return f"《{row.title}》{label}。"


def progress(row):
    stage = f" {row.current_stage}" if row.current_stage and row.current_stage != row.status else ""
    duration = stamp(row.duration_ms / 1000) if row.duration_ms else "时长待探测"
    error = f" | {row.error_message}" if row.error_message else ""
    return f"{row.title} | {duration} | {row.status}{stage}{error}"


class VideoNotice(ValueError):
    """可直接展示的授权或时间范围提示，不包含内部异常信息。"""


def duration_answer(row, seconds=None, *, en=False):
    if not row.duration_ms:
        return f"{row.title}: duration unknown." if en else f"《{row.title}》的时长暂未确定。"
    length = stamp(row.duration_ms / 1000).removesuffix(".000")
    if seconds is None:
        return f"{row.title} · {length}"
    if not math.isfinite(seconds) or not 0 <= seconds < 360000:
        raise ValueError("时间点必须在 0 到 360000 秒之间")
    point = stamp(seconds).removesuffix(".000")
    outside = round(seconds * 1000) >= row.duration_ms
    if en:
        relation = "outside" if outside else "within"
        return f"{point} is {relation} the playback range of {row.title} (duration {length})."
    relation = "不在可播放范围内" if outside else "在可播放范围内"
    return f"《{row.title}》时长 {length}，{point} {relation}。"


@dataclass
class ToolContext:
    conversation_id: UUID
    current_video_id: UUID | None = None
    vision: bool = False
    trace: Callable[..., None] | None = None
    source: str | None = None
    question: str = ""
    model: object = None
    seen: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)
    summary_quotes: dict = field(default_factory=dict)
    output_keys: set = field(default_factory=set)
    visible: set | None = None
    refs: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    frames_left: int = 8
    frame_memo: object | None = None
    opened: str = ""
    operation: str = ""
    notice: str = ""
    touched: set = field(default_factory=set)
    expand_context: bool = False
    discussion: bool = False
    timelines: dict = field(default_factory=dict)
    pinned: dict | None = None
    resume_hint: str = ""
    plan_on_resume: bool = False
    ordered_summary: bool = False
    requested_video: UUID | None = None
    task_ids: dict = field(default_factory=dict)
    request: TurnInput | None = None
    visualization_context: dict | None = None
    # 仅在本轮复用已验证轨迹，不写入待答或模型上下文。
    validated_trace: dict | None = field(default=None, repr=False)
    problem: dict | None = None
    learning_drafts: list[dict] = field(default_factory=list)
    learning: bool = False
    original_code: bool = False
    code_messages: dict[str, list[str]] = field(default_factory=dict, repr=False)
    allow_locate: bool = False
    learning_goals: tuple[str, ...] = ()
    visualization_commands: list = field(default_factory=list)

    def need(self, row, *, start_ms=None):
        self.check_target(row)
        video = str(row.id)
        if self.task_ids.get(video, str(row.task_id)) != str(row.task_id):
            raise ValueError("视频任务已变化，请重试")
        if row.duration_ms and type(start_ms) is int and start_ms >= row.duration_ms:
            raise VideoNotice(duration_answer(row, start_ms / 1000, en=english(self.question)))
        self.requested_video = row.id
        self.task_ids[video] = str(row.task_id)
        require_ready(row)

    def single_video_notice(self):
        return ("Please select one video to analyze at a time." if english(self.question)
                else "一次只能分析一个视频，请选择一个视频后再提问。")

    def completed_frames(self, row):
        return self.frame_memo.completed(row) if self.frame_memo else set()

    def prepare_frames(self, row, timestamps, *, neighbors=False):
        for t in timestamps:
            if math.isfinite(t) and row.duration_ms and t * 1000 >= row.duration_ms:
                raise VideoNotice(duration_answer(row, t, en=english(self.question)))
        if not self.vision:
            raise VideoNotice(
                "本轮未授权读取画面。请检查画面分析配置。"
            )
        if os.getenv("DASHSCOPE_VISION_ENABLED", "false").strip().lower() not in {
            "1",
            "true",
            "yes",
        }:
            raise VideoNotice("服务端未启用画面分析，请检查 DASHSCOPE_VISION_ENABLED 配置。")
        times = list(dict.fromkeys(timestamps))
        if not times:
            raise VideoNotice("请指定至少一个抽帧时间。")
        cached = self.completed_frames(row)
        if len(set(times) - cached) > self.frames_left:
            raise VideoNotice(f"本题剩余 {self.frames_left} 帧，无法一次抽取 {len(times)} 帧。")
        if any(not math.isfinite(t) or not 0 <= t < 360000 for t in times):
            raise VideoNotice("抽帧时间无效")
        if neighbors and len(times) == 1:
            center = times[0]
            for t in (round(center - 0.8, 3), round(center + 0.8, 3)):
                if t not in cached and len(set(times) - cached) >= self.frames_left:
                    continue
                if 0 <= t < 360000:
                    times.append(t)
            times.sort()
        self.need(row)
        return times

    def remaining_targets(self, calls, tools):
        """复用工具的准备步骤，仅收集依赖，不执行副作用。"""
        current = ""
        for call in calls:
            name = call["name"]
            if name not in tools:
                continue
            args = tools[name].args_schema.model_validate(call["args"]).model_dump()
            target = args.get("video_id") or current
            try:
                if name == "load_video":
                    if args["action"] == "switch":
                        current = str(self.select(target).id)
                elif name == "create_output":
                    self.need(self.select(target))
                elif name == "get_frames":
                    if self.vision:
                        self.prepare_frames(
                            self.select(target), args["timestamps"], neighbors=args["neighbors"]
                        )
                elif name in {"search_video", "get_video_content"}:
                    self.prepare_read(self.select(target), args["start_ms"], args["end_ms"], args["segment_type"])
            except AwaitVideo:
                continue

    def check_target(self, row):
        if self.touched and row.id not in self.touched:
            raise VideoNotice(self.single_video_notice())
        if self.requested_video is not None and row.id != self.requested_video:
            raise ValueError("取证目标与用户指定的视频不符")
        if self.pinned is not None and self.pinned.get(str(row.id)) != str(row.task_id):
            raise ValueError("自动续答不能访问其他任务")
        return row

    def scope(self):
        target = self.requested_video or self.current_video_id
        return sorted(self.touched or ({target} if target else set()))

    def videos(self):
        return TaskRepository().videos_for_conversation(self.conversation_id)

    def select(self, key=""):
        rows = self.videos()
        if not key:
            key = str(self.requested_video or self.current_video_id or "")
        if key.isdecimal() and len(key) <= 8 and 1 <= int(key) <= len(rows):
            return self.check_target(rows[int(key) - 1])
        matches = [row for row in rows if str(row.id) == key or row.title == key]
        if len(matches) != 1:
            raise ValueError("请从本会话视频列表中选择唯一编号")
        return self.check_target(matches[0])

    def video_list_answer(self, *, current_only=False):
        """用当前会话的任务状态生成用户可读清单，不输出内部标识。"""
        rows = self.videos()
        en = english(self.question)
        if not rows:
            return "No videos in this conversation." if en else "当前会话还没有视频。"
        if current_only:
            current = next((row for row in rows if row.id == self.current_video_id), rows[-1])
            number = rows.index(current) + 1
            title = " ".join(current.title.split())
            duration = f"（{stamp(current.duration_ms / 1000).split('.')[0]}）" if current.duration_ms else ""
            if en:
                return f"Currently analyzing video {number}: {title}."
            return f"当前分析的是视频 {number}《{title}》{duration}。"
        ready = sum(row.status == "READY" for row in rows)
        labels = {
            "PENDING": ("排队中", "Queued"),
            "PROCESSING": ("解析中", "Processing"),
            "PAUSED": ("已暂停", "Paused"),
            "RETRYING": ("重试中", "Retrying"),
            "FAILED": ("解析失败", "Failed"),
            "CANCELLED": ("已取消", "Cancelled"),
            "READY": ("解析完成", "Ready"),
        }
        header = (
            f"Videos in this conversation: {len(rows)}. Ready: {ready}."
            if en
            else f"当前会话共 {len(rows)} 个视频，已解析完成 {ready} 个。"
        )
        lines = [header]
        for index, row in enumerate(rows, 1):
            parts = [f"{index}. {' '.join(row.title.split())}"]
            if row.duration_ms:
                parts.append(stamp(row.duration_ms / 1000).split(".")[0])
            if ready != len(rows):
                parts.append(labels.get(row.status, ("状态未知", "Unknown"))[int(en)])
            if row.id == self.current_video_id:
                parts.append("Current" if en else "当前视频")
            lines.append(" · ".join(parts))
        return "\n".join(lines)

    def listing(self, videos=None):
        return (
            "\n".join(
                f"{'*' if row.id == self.current_video_id else ' '} {n}. {progress(row)} | video_id={row.id}"
                for n, row in enumerate(self.videos() if videos is None else videos, 1)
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

    def record_summary(self, row, summary, records, *, compact=False):
        body = summary.brief.splitlines()[0] if compact else summary.markdown or summary.brief
        claims = summary.claims
        title = " ".join(row.title.split())
        self.summaries.append(body if compact or not title else f"## {title}\n\n{body}")
        for claim in claims:
            for ref in claim["sources"]:
                sid, kind, a, b, _ = records[int(ref["id"][1:]) - 1]
                key = f"R{len(self.refs) + 1}"
                self.record(row, key, kind, a, b, sid)
                self.summary_quotes[key] = ref["quote"]
                self.output_keys.add(key)
        return self.summaries[-1]


    def prepare_read(self, row, start_ms, end_ms, segment_type):
        if segment_type not in {
            "",
            "SUBTITLE",
            "ASR",
            "OCR",
            "FRAME_DESCRIPTION",
            "VIDEO_METADATA",
        }:
            raise ValueError("资料类型无效。读取字幕可省略 segment_type")
        if row.status != "READY":
            row = self.select(str(row.id))
        self.need(row, start_ms=start_ms)
        return row, start_ms, end_ms

    def read(self, row, query="", start_ms=0, end_ms=None, segment_type="", *, locate=False):
        self.check_target(row)
        row, start, end = self.prepare_read(row, start_ms, end_ms, segment_type)
        self.touched.add(row.id)
        return self._read(row, query, start, end, segment_type, locate=locate)

    def _read(self, row, query, start_ms, end_ms, segment_type, *, locate=False):
        limit = 8 if query else 40
        hits, result = self.lookup(
            self.conversation_id, row.task_id, start_ms, end_ms, segment_type, query, locate=locate
        )
        lines = [f"视频 {row.id} | {progress(row)}"]
        previous = (
            {
                ref["segment_id"]: key
                for key, ref in self.refs.items()
                if ref["segment_id"]
                and ref["task_id"] == str(row.task_id)
                and key in self.origins
                and key in (self.visible or ())
            }
            if self.expand_context
            else {}
        )
        repeated = []
        retrieval(row.id, query, start_ms, end_ms, segment_type, hits, result)
        if result:
            candidates = hits
            hits = list(result.hits)
            lines.append(result.status)
            speech = [r for r in candidates if r[1] in ("ASR", "SUBTITLE")]
            if locate and segment_type in ("", "ASR", "SUBTITLE"):
                self.timelines.setdefault(str(row.task_id), set())
                # 仅标记完整交给模型的字幕序列，其他检索结果只用于局部定位。
                if speech and len(speech) <= 180 and sum(len(r[4]) for r in speech) <= 6000 and all(
                        len(r[4]) <= 1200 for r in speech):
                    hits = speech
                    self.timelines[str(row.task_id)] = {str(r[0]) for r in speech}
                    lines.append("请求范围内的字幕时间线已完整提供，按主题选择实际起点，直接返回 locations。")
                else:
                    hits = sorted(hits[:limit], key=lambda r: r[2])
                    lines.append("仅展示检索命中，请按需补查目标区间。")
                limit = len(hits)
            elif self.discussion:
                # 延伸请求只有一次预取，避免将标题和生成描述当作场景证据。
                limit = 20
                spoken = [r for r in hits if r[1] in {"ASR", "SUBTITLE", "OCR"}]
                hits = with_neighbors(spoken, candidates, limit=limit, query=query)
            elif self.expand_context and hits:
                # 候选已按会话、任务和请求区间过滤。原始排名优先，额外额度补相邻口述和同步画面文字。
                hits = with_neighbors(hits[:limit], candidates, query=query)
                limit = 14
        terms = keywords(query or self.question)
        if any(r[1] == "OCR" for r in hits[:limit]):
            lines.append("OCR 仅证明画面文字，结合口述核对关键条件与数据。")
        if self.vision and self.frames_left:
            candidates_ms = sorted({r[2] for r in hits[:limit] if r[1] == "FRAME_DESCRIPTION"})
            if candidates_ms:
                seconds = ", ".join(str(t / 1000) for t in candidates_ms)
                lines.append(f"已索引关键帧（秒）：{seconds}。描述仅供定位。按所问步骤选择相关时间用 get_frames 核对，"
                             f"最多 {self.frames_left} 帧。只描述可见操作，不补全未采样过程。")
        for sid, kind, start, end, content in hits[:limit]:
            if kind == "OCR" and len(content) > 1200:
                content = excerpt(Cue(str(sid), start/1000, end/1000, content), terms, limit=1200).text
            prior = previous.get(str(sid))
            if prior and self.seen[prior].text == content[:1200]:
                repeated.append(prior)
                continue
            key = f"S{len(self.seen) + 1:04}"
            # 检索的生成描述只能作定位，真正的画面证据仍完整保留。
            self.seen[key] = Cue(key, start / 1000, end / 1000, content[:1200])
            self.record(row, key, kind, start, end, sid)
            if self.discussion:
                lines.append(kind)
            elif not locate or kind not in ("ASR", "SUBTITLE"):
                lines.append(f"{kind} segment_id={sid}")
            lines.append(self.seen[key].render())
        if repeated:
            lines.append("重复命中，原文见上文 " + ",".join(repeated))
        if not hits:
            lines.append("没有匹配的已解析资料。")
        if len(hits) > limit:
            lines.append("仅显示部分片段，请缩小时间范围。")
        return "\n".join(lines)

    def lookup(self, conversation, task, start_ms, end_ms, segment_type, query, *, locate=False):
        with span("retrieval", task_id=task, conversation_id=conversation) as meta:
            hits = SegmentRepository().evidence(
                conversation,
                task,
                start_ms=start_ms,
                end_ms=end_ms,
                segment_type=segment_type,
                limit=None if query else 41,
            )
            # 工具层会按问题类型扩展一次，避免二次扩展把邻居再次当作中心。
            expand = not (self.expand_context or self.discussion or locate)
            result = search(hits, query, trace=self.trace, expand=expand) if query else None
            meta.update(mode=result.status if result else "range", count=len(result.hits if result else hits))
            return hits, result
