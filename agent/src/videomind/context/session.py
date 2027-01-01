"""本轮视频范围、待答需求、检索结果和证据归属。"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

if TYPE_CHECKING:
    from videomind.core.planner import TurnInput

from videomind.rag.chunking import with_neighbors
from videomind.rag.hybrid import SearchResult, query_terms, search
from videomind.rag.retrieval import excerpt
from videomind.rag.tokenization import keywords
from videomind.runtime.observability import span
from videomind.runtime.telemetry import retrieval
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.utils import english
from videomind.video.boundaries import TOPIC_CHANGE, topic_span, topic_window
from videomind.video.media import Cue, stamp
from videomind.video.tables import normalize_ocr, table_excerpt
from videomind.workflow.coverage import AwaitVideo, require, require_all

# 只问“当前/目前分析的是哪个视频”时回答当前选中项，不必列出全部会话视频。
CURRENT_VIDEO_QUESTION = re.compile(
    r"(?:当前|目前|现在|正在|选中)[^，。！？?？\n]{0,12}(?:哪个|哪一个?|哪段|什么)[^，。！？?？\n]{0,4}视频"
    r"|^(?:当前|目前|现在)的?视频(?:是|指)?(?:什么|哪个|哪个视频)?[？?]?$"
)


def short_transcript(speech):
    """只在同一次取证能展示全部原文时省去排序。"""
    return (0 < len(speech) <= 140 and sum(len(r[4]) for r in speech) <= 5000
            and all(len(r[4]) <= 1200 for r in speech))


def public_progress(row):
    labels = {"READY": "解析完成", "FAILED": "解析失败，请检查来源后重试",
              "CANCELLED": "解析已取消", "PAUSED": "解析已暂停", "RETRYING": "正在等待重试",
              "PENDING": "正在排队", "PARTIAL": "已部分解析"}
    label = labels.get(row.status, "正在解析")
    count = f"，已完成 {row.completed_parts}/{row.total_parts} 段" if row.total_parts else ""
    return f"《{row.title}》{label}{count}。"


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


class VideoNotice(ValueError):
    """可直接展示的授权或时间范围提示，不包含内部异常信息。"""


def duration_difference(a, b, *, en=False):
    if a.id == b.id:
        raise ValueError("请指定两个不同的视频")
    if not a.duration_ms or not b.duration_ms:
        return "Duration unknown." if en else "有视频时长尚未确定，暂时无法计算差值。"
    longer, shorter = sorted((a, b), key=lambda r: r.duration_ms, reverse=True)
    delta = longer.duration_ms - shorter.duration_ms
    if not delta:
        return "Both videos have the same duration." if en else "两个视频时长相同，相差 0 秒。"
    diff = _delta_text(delta, en)
    if en:
        return f"{diff}. Longer: {longer.title}."
    return f"{diff}，《{longer.title}》更长。"


def _delta_text(delta, en):
    minutes, seconds = divmod((delta + 500) // 1000, 60)
    exact = stamp(delta / 1000).removeprefix("00:").removesuffix(".000")
    if en:
        return f"Difference: {exact} (about {minutes} min {seconds} s)"
    rounded = f"{minutes} 分 {seconds} 秒" if minutes else f"{seconds} 秒"
    return f"相差 {exact}（约 {rounded}）"


def duration_extremes(rows, *, en=False):
    durations = [r.duration_ms for r in rows]
    if not all(durations):
        return "Some durations are unknown." if en else "存在未知时长，暂时无法确定全部视频的最长与最短差值。"
    high, low = max(durations), min(durations)
    if high == low:
        return "All videos have the same duration." if en else "所有视频时长相同，相差 0 秒。"

    def labels(ms):
        return ", ".join(str(i) for i, duration in enumerate(durations, 1) if duration == ms)

    diff = _delta_text(high - low, en)
    if en:
        return f"Longest: video {labels(high)}. Shortest: video {labels(low)}. {diff}."
    return f"最长为视频 {labels(high)}，最短为视频 {labels(low)}，{diff}。"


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


def balance_sources(hits, candidates, query):
    """限定区间内用少量文本补齐被密集画面挤掉的语音或 OCR，保留首批命中顺序。"""
    if not hits or len(candidates) > 500:
        return hits
    known = {r[0] for r in hits}
    direct = [r for r in candidates if r[1] in {"SUBTITLE", "ASR", "OCR"}]
    if len(direct) <= 18 and sum(len(r[4]) for r in direct) <= 2000:
        return [*hits, *(r for r in direct if r[0] not in known)]
    # 排名可能偏向另一章节的同名概念。独立补充匹配的语音和首批命中附近的上下句。
    terms = keywords(query)
    extra = []
    speech = [r for r in direct if r[1] != "OCR"]
    centers = {r[0] for r in hits[:5]}
    for i, r in enumerate(speech):
        if r[0] in known:
            continue
        score = len(terms & keywords(r[4]))
        adjacent = any(
            other[0] in centers and max(r[2], other[2]) - min(r[3], other[3]) <= 3000
            and not TOPIC_CHANGE.search(max(r, other, key=lambda x: x[2])[4][:48])
            for other in speech[max(0, i - 1) : i + 2]
        )
        if score >= 2 or adjacent:
            extra.append((score + 2 * adjacent, r))
    result = list(hits)
    remaining = 640
    for _, row in sorted(extra, key=lambda x: -x[0]):
        if len(row[4]) <= remaining:
            result.append(row)
            remaining -= len(row[4])
            if len(result) >= len(hits) + 4:
                break
    return result


@dataclass
class ToolContext:
    conversation_id: UUID
    current_video_id: UUID | None = None
    output_dir: Path = Path("outputs")
    vision: bool = False
    trace: Callable[..., None] | None = None
    source: str | None = None
    question: str = ""
    model: object = None
    seen: dict = field(default_factory=dict)
    origins: dict = field(default_factory=dict)
    review_cache: dict | None = None
    summary_quotes: dict = field(default_factory=dict)
    output_keys: set = field(default_factory=set)
    visible: set | None = None
    refs: dict = field(default_factory=dict)
    visualizations: list[dict] = field(default_factory=list)
    steps: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    visible_turns: tuple = ()
    summary_slots: dict = field(default_factory=dict)
    frames_left: int = 4
    batch_frames: int = 16
    cached_search: Callable | None = None
    rewrite: Callable | None = None
    frame_memo: object | None = None
    opened: str = ""
    operation: str = ""
    notice: str = ""
    touched: set = field(default_factory=set)
    expand_context: bool = False
    sample_hint: tuple[UUID, float] | None = None
    discussion: bool = False
    topic: str = ""
    topic_scoped: bool = False
    compare_sources: bool = False
    comparison_request: str = ''
    complete_speech: bool = False
    dimensions: tuple[str, ...] = ()
    comparison_notes: dict = field(default_factory=dict)
    timelines: dict = field(default_factory=dict)
    subtask: bool = False
    pinned: dict | None = None
    resume_hint: str = ""
    plan_on_resume: bool = False
    ordered_summary: bool = False
    requested_video: UUID | None = None
    needs: dict = field(default_factory=dict)
    task_ids: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)
    request: TurnInput | None = None
    parent_request: TurnInput | None = None
    field_status: dict[str, str] = field(default_factory=dict)
    verified_cells: dict[str, str] = field(default_factory=dict)

    def need(self, row, mode, start=None, end=None):
        video = str(row.id)
        if self.task_ids.get(video, str(row.task_id)) != str(row.task_id):
            raise ValueError("视频任务已变化，请重试")
        if mode == "range" and row.duration_ms and type(start) is int and start >= row.duration_ms:
            raise VideoNotice(duration_answer(row, start / 1000, en=english(self.question)))
        try:
            require(row, mode, start, end)
        except AwaitVideo as exc:
            wait = exc
        else:
            wait = None
        self.task_ids[video] = str(row.task_id)
        item = {"mode": mode, "start": start, "end": end}
        entries = self.needs.setdefault(video, [])
        if item not in entries:
            entries.append(item)
        if wait:
            raise wait

    def need_all(self, rows, mode, start=None, end=None):
        spec = {"mode": mode, "start": start, "end": end}
        require_all(((row, spec) for row in rows), self.need)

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
        ranges = self.ranges(row)
        if ranges and any(not any(a <= t * 1000 < b for a, b in ranges) for t in times):
            raise VideoNotice("超出原问题的时间范围")
        if neighbors and len(times) == 1:
            center = times[0]
            for t in (round(center - 0.8, 3), round(center + 0.8, 3)):
                if t not in cached and len(set(times) - cached) >= self.frames_left:
                    continue
                if (
                    0 <= t < 360000
                    and any(
                        a <= min(t, center) * 1000 and max(t, center) * 1000 < b for a, b in row.coverage
                    )
                    and (
                        not ranges
                        or any(
                            a <= min(t, center) * 1000 and max(t, center) * 1000 < b for a, b in ranges
                        )
                    )
                ):
                    times.append(t)
            times.sort()
        self.need(row, "range", int(min(times) * 1000), int(max(times) * 1000) + 1)
        return times

    def prepare_output(self, row, partial):
        if self.ranges(row):
            raise ValueError("区间问题请读取指定区间原文进行回答")
        self.need(row, "any" if partial else "full")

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
                elif name == "create_visualization":
                    if target or args.get("source_ids") or self.pinned is not None:
                        self.need(self.select(target), "any")
                elif name == "create_output":
                    self.prepare_output(self.select(target), args["partial"])
                elif name == "get_frames":
                    if self.vision:
                        self.prepare_frames(
                            self.select(target), args["timestamps"], neighbors=args["neighbors"]
                        )
                else:
                    rows = [self.select(k) for k in args.get("video_ids") or [target]]
                    self.prepare_read(rows, args["start_ms"], args["end_ms"], args["segment_type"])
            except AwaitVideo:
                continue

    def ranges(self, row):
        needs = self.limits.get(str(row.id), [])
        if any(n["mode"] != "range" for n in needs):
            return []
        ranges = []
        for start, end in sorted((n["start"], n["end"]) for n in needs):
            if ranges and start <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
            else:
                ranges.append((start, end))
        return ranges

    def check_target(self, row):
        if self.requested_video is not None and row.id != self.requested_video:
            raise ValueError("取证目标与用户指定的视频不符")
        if self.pinned is not None and self.pinned.get(str(row.id)) != str(row.task_id):
            raise ValueError("自动续答不能访问其他任务")
        return row

    def partial_label(self):
        partial = [
            public_progress(row) for row in self.videos() if row.id in self.touched and row.status != "READY"
        ]
        return "【仅依据已解析资料】" + "；".join(partial) + "\n" if partial else ""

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

    def video_list_answer(self):
        """用当前会话的任务状态生成用户可读清单，不输出内部标识。"""
        rows = self.videos()
        en = english(self.question)
        if not rows:
            return "No videos in this conversation." if en else "当前会话还没有视频。"
        if CURRENT_VIDEO_QUESTION.search((self.question or "").strip()):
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
            "PARTIAL": ("部分已解析", "Partially processed"),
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

    def visualization_sources(self, row):
        return {
            key: {
                "type": ref["type"],
                "start_ms": ref["start_ms"],
                "excerpt": self.summary_quotes.get(key) or self.seen[key].text,
            }
            for key, ref in self.refs.items()
            if ref["task_id"] == str(row.task_id)
            and ref["type"] != "FRAME_DESCRIPTION"
            and (
                key in self.summary_quotes
                or (key in self.seen and (self.visible is None or key in self.visible))
            )
        }

    def record_summary(self, row, summary, records, *, compact=False):
        body = summary.brief.splitlines()[0] if compact else summary.markdown or summary.brief
        claims = summary.claims
        if compact and self.summary_slots and len(claims) > 1:
            claims = claims[:1]
            body = claims[0]["answer"].strip()
        if row.status != "READY":
            body = f"仅概括已解析部分。{public_progress(row)}\n{body}"
        if self.summary_slots:
            self.summary_slots[row.id] = body
        title = " ".join(row.title.split())
        self.summaries.append(body if compact or not title else f"## {title}\n\n{body}")
        for claim in claims:
            for ref in claim["sources"]:
                sid, kind, a, b, _ = records[int(ref["id"].split("-")[0][1:]) - 1]
                key = f"R{len(self.refs) + 1}"
                self.record(row, key, kind, a, b, sid)
                self.summary_quotes[key] = ref["quote"]
                self.output_keys.add(key)
        return self.summaries[-1]

    def _bounds(self, row, start_ms, end_ms):
        ranges = self.ranges(row)
        if ranges:
            matches = [(a, b) for a, b in ranges if start_ms < b and (end_ms is None or end_ms > a)]
            if len(matches) != 1:
                raise ValueError("请分别读取原问题指定的时间范围")
            a, b = matches[0]
            start_ms = max(a, start_ms)
            end_ms = min(b, end_ms if end_ms is not None else b)
        return start_ms, end_ms

    def prepare_read(self, rows, start_ms, end_ms, segment_type):
        if segment_type not in {
            "",
            "SUBTITLE",
            "ASR",
            "OCR",
            "FRAME_DESCRIPTION",
            "VIDEO_METADATA",
        }:
            raise ValueError("资料类型无效。读取字幕可省略 segment_type")
        targets = []
        requests = []
        for row in rows:
            if row.status != "READY":
                row = self.select(str(row.id))
            start, end = self._bounds(row, start_ms, end_ms)
            targets.append((row, start, end))
            if segment_type != "VIDEO_METADATA":
                spec = {"mode": "any"}
                if start or end is not None:
                    spec = {
                        "mode": "range",
                        "start": start,
                        "end": end if end is not None else start + 1,
                    }
                requests.append((row, spec))
        require_all(requests, self.need)
        return targets

    def read(self, row, query="", start_ms=0, end_ms=None, segment_type=""):
        return self.read_many([row], query, start_ms, end_ms, segment_type)

    def read_many(self, rows, query, start_ms, end_ms, segment_type, *, locate=False):
        targets = self.prepare_read(rows, start_ms, end_ms, segment_type)
        self.touched.update(row.id for row, _, _ in targets)
        if self.subtask and len(targets) == 1:
            self.current_video_id = targets[0][0].id
        return "\n".join(self._read(row, query, a, b, segment_type, locate=locate) for row, a, b in targets)

    def _read(self, row, query, start_ms, end_ms, segment_type, *, locate=False):
        limit = 8 if query else 40
        if query and self.cached_search and row.status == "READY" and not locate:
            args = (self.conversation_id, row.task_id, start_ms, end_ms, segment_type, query)
            if self.comparison_request and not self.seen:
                hits, result = self.cached_search(*args, True)
            else:
                hits, result = self.cached_search(*args)
        else:
            hits, result = self.lookup(
                self.conversation_id, row.task_id, start_ms, end_ms, segment_type, query, locate=locate
            )
        compact = self.subtask and self.pinned is not None
        lines = ["当前视频"] if compact else [f"视频 {row.id} | {progress(row)}"]
        previous = (
            {
                ref["segment_id"]: key
                for key, ref in self.refs.items()
                if ref["segment_id"]
                and ref["task_id"] == str(row.task_id)
                and key in self.origins
                and key in (self.visible or ())
            }
            if compact or self.expand_context
            else {}
        )
        repeated = []
        retrieval(row.id, query, start_ms, end_ms, segment_type, hits, result)
        if result:
            candidates = hits
            hits = list(result.hits)
            lines.append(result.status)
            speech = [r for r in candidates if r[1] in ("ASR", "SUBTITLE")]
            if hits and not self.seen and not locate:
                anchor = next((r for r in hits if r[1] != "VIDEO_METADATA"), None)
                if anchor:
                    self.sample_hint = row.id, (anchor[2] + anchor[3]) / 2000
            window = None if locate else topic_span(self.question, [(r[2],r[4]) for r in speech])
            if window:
                # 优先明确主题内的命中，保留转场后的检索结果供核对，不截掉较晚的证据。
                within = [r for r in candidates if window[0] <= r[2] < window[1]]
                ranked = [*within[:2], *[r for r in hits if r in within], *within[-2:], *hits]
                hits = list({r[0]:r for r in ranked}.values())[:16]
                lines.append("优先核对指定主题。转场前后按不同条件分别引用，不能借用其他主题的数值。")
                self.topic_scoped = True
            if "主题范围" in result.status:
                self.topic_scoped = True
                lines.append("这些资料属于当前子主题。保留本段约定和计量单位，勿套用其他变体的结论。")
            if locate and segment_type in ("", "ASR", "SUBTITLE"):
                self.timelines.setdefault(str(row.task_id), set())
                # 短片用完整时间线区分预告、首次讲解与重复。长片只给命中附近的窗口。
                speech = [r for r in candidates if r[1] in ("ASR", "SUBTITLE")]
                if (speech and len(speech) <= 180 and sum(len(r[4]) for r in speech) <= 6000
                        and all(len(r[4]) <= 1200 for r in speech)):
                    hits = speech
                    self.timelines[str(row.task_id)] = {str(r[0]) for r in speech}
                    lines.append("请求范围内的字幕时间线已完整提供，按主题选择实际起点，直接返回 locations。")
                else:
                    hits = sorted(with_neighbors(hits, candidates, query=query), key=lambda r: r[2])
                    lines.append("仅命中附近片段，必要时补查指定区间，不要将最早命中当作起点。")
                limit = len(hits)
            elif self.topic_scoped and hits:
                # 条件和结论可能分成相邻两句，在当前主题中补齐后按时间展示。
                hits = sorted(with_neighbors(hits, candidates, limit=24, query=query), key=lambda r: r[2])
                limit = len(hits)
            elif (not self.seen and self.expand_context and speech
                    and re.search("[一-鿿]", self.question)
                    and (self.question.count("？") + self.question.count("?") >= 2
                         or re.search(r"哪[两三四五几2-5][个条种项]|分别", self.question))
                    and sum(english(r[4]) for r in speech) > len(speech) * 0.7):
                # 英文口述常把对象、实验条件和结果拆到不同句。短片给连续原文，长片加宽邻域。
                if len(speech) <= 200 and sum(len(r[4]) for r in speech) <= 16000:
                    hits = sorted([*speech, *(r for r in hits if r[1] in ("OCR","FRAME_DESCRIPTION"))],
                                  key=lambda r: r[2])
                else:
                    hits = sorted(with_neighbors(hits[:8], candidates, query=query, limit=38), key=lambda r: r[2])
                limit = len(hits)
                lines.append("按用户的问题逐项查找对应英文段落。数字与相邻的实验条件、对象或结果一起引用。")
            elif (self.compare_sources or (self.expand_context and re.search("都有哪些|都在哪些|全部列|列全", self.question))) and not self.seen:
                if short_transcript(speech):
                    visual = [r for r in hits if r[1] in ("OCR", "FRAME_DESCRIPTION")]
                    hits = sorted([*speech, *visual], key=lambda r: r[2])
                    self.complete_speech = not (window or start_ms or end_ms or segment_type or self.topic_scoped)
                    lines.append("本片完整口述时间线。按问题维度分别引用原文，未提及的细节不要推断。")
                else:
                    hits = balance_sources(with_neighbors(hits, candidates, query=query), candidates, query) if hits else []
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
                if compact and not self.seen:
                    hits = balance_sources(hits, candidates, query)
                    limit = len(hits)
        terms = query_terms(query or self.question)
        if any(r[1] == "OCR" for r in hits[:limit]):
            lines.append("OCR 仅证明画面文字。口述和表格可能互补，分开核对对象与单位，不能以口述未提及否定画面。")
        if self.vision and self.frames_left:
            candidates_ms = sorted({r[2] for r in hits[:limit] if r[1] == "FRAME_DESCRIPTION"})
            if candidates_ms:
                seconds = ", ".join(str(t / 1000) for t in candidates_ms)
                lines.append(f"已索引关键帧（秒）：{seconds}。描述仅供定位。按所问步骤选择相关时间用 get_frames 核对，"
                             f"最多 {self.frames_left} 帧。只描述可见操作，不补全未采样过程。")
        for sid, kind, start, end, content in hits[:limit]:
            if kind == "OCR":
                content = normalize_ocr(content)
                if len(content) > 1200:
                    content = table_excerpt(content, terms, 1200) or excerpt(
                        Cue(str(sid), start/1000, end/1000, content), terms, limit=1200
                    ).text
            prior = previous.get(str(sid))
            width = 180 if compact and kind == "FRAME_DESCRIPTION" else 1200
            if prior and self.seen[prior].text == content[:width]:
                repeated.append(prior)
                continue
            key = f"S{len(self.seen) + 1:04}"
            # 检索的生成描述只能作定位，真正的画面证据仍完整保留。
            self.seen[key] = Cue(key, start / 1000, end / 1000, content[:width])
            self.record(row, key, kind, start, end, sid)
            if self.discussion:
                lines.append(kind)
            elif not locate or kind not in ("ASR", "SUBTITLE"):
                lines.append(kind if compact else f"{kind} segment_id={sid}")
            lines.append(self.seen[key].render())
        if repeated:
            lines.append("重复命中，原文见上文 " + ",".join(repeated))
        if not hits:
            lines.append("没有匹配的已解析资料。")
        if len(hits) > limit:
            lines.append("仅显示部分片段，请缩小时间范围。")
        return "\n".join(lines)

    def lookup(self, conversation, task, start_ms, end_ms, segment_type, query, *, locate=False, whole=False):
        with span("retrieval", task_id=task, conversation_id=conversation) as meta:
            hits = SegmentRepository().evidence(
                conversation,
                task,
                start_ms=start_ms,
                end_ms=end_ms,
                segment_type=segment_type,
                limit=None if query else 41,
            )
            if whole and query and not (locate or start_ms or end_ms or segment_type):
                speech = [r for r in hits if r[1] in ("ASR", "SUBTITLE")]
                if (len(speech)>=2 and short_transcript(speech) and any(re.search("[一-鿿]",r[4]) for r in speech)
                        and not any(r[1] in ("OCR","FRAME_DESCRIPTION") for r in hits)
                        and not topic_span(query, [(r[2], r[4]) for r in speech])):
                    result = SearchResult(speech, "完整口述", {})
                    meta.update(mode=result.status, count=len(speech))
                    return hits, result
            if (query and not locate and not self.compare_sources and (self.topic or self.question)
                    and segment_type in ("", "SUBTITLE", "ASR")):
                focus = topic_window(hits, self.topic or self.question, inferred=not self.topic)
                if focus:
                    hits = focus
                    meta["topic_scoped"] = True
            # 工具层会按问题类型扩展一次，避免二次扩展把邻居再次当作中心。
            expand = not (self.expand_context or self.discussion or self.compare_sources or locate or meta.get("topic_scoped"))
            result = search(hits, query, trace=self.trace, rewrite=self.rewrite, expand=expand) if query else None
            if result and meta.get("topic_scoped"):
                result.status += f"（主题范围 {hits[0][2]/1000:.1f}–{hits[-1][3]/1000:.1f}s）"
            meta.update(mode=result.status if result else "range", count=len(result.hits if result else hits))
            return hits, result
