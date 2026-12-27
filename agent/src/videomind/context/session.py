"""本轮视频范围、待答需求、检索结果和证据归属。"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

from videomind.core.telemetry import retrieval
from videomind.rag.hybrid import search
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.video.media import Cue, stamp
from videomind.workflow.coverage import AwaitVideo, require, require_all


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
    summary_quotes: dict = field(default_factory=dict)
    output_keys: set = field(default_factory=set)
    visible: set | None = None
    refs: dict = field(default_factory=dict)
    files: list = field(default_factory=list)
    summaries: list = field(default_factory=list)
    frames_left: int = 4
    opened: str = ""
    operation: str = ""
    touched: set = field(default_factory=set)
    pinned: dict | None = None
    resume_hint: str = ""
    needs: dict = field(default_factory=dict)
    task_ids: dict = field(default_factory=dict)
    limits: dict = field(default_factory=dict)

    def need(self, row, mode, start=None, end=None):
        video = str(row.id)
        if self.task_ids.get(video, str(row.task_id)) != str(row.task_id):
            raise ValueError("视频任务已变化，请重试")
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

    def prepare_frames(self, row, timestamps):
        if not self.vision:
            raise ValueError("未授权查看画面，需要 --vision")
        if os.getenv("DASHSCOPE_VISION_ENABLED", "false").strip().lower() not in {"1", "true", "yes"}:
            raise ValueError("请在 .env 开启 DASHSCOPE_VISION_ENABLED=true")
        times = list(dict.fromkeys(timestamps))
        if not times or len(times) > self.frames_left:
            raise ValueError(f"本轮还可抽取 {self.frames_left} 帧")
        if any(
            not math.isfinite(t) or not 0 <= t < 360000 or (row.duration_ms and t * 1000 >= row.duration_ms)
            for t in times
        ):
            raise ValueError("抽帧时间无效")
        ranges = self.ranges(row)
        if ranges and any(not any(a <= t * 1000 < b for a, b in ranges) for t in times):
            raise ValueError("超出原问题的时间范围")
        self.need(row, "range", int(min(times) * 1000), int(max(times) * 1000) + 1)
        return times

    def prepare_output(self, row, kind, partial):
        if self.ranges(row) and kind != "note":
            raise ValueError("区间问题请读取指定区间原文进行回答")
        self.need(row, "any" if partial or kind == "note" else "full")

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
                    self.prepare_output(self.select(target), args["type"], args["partial"])
                elif name == "get_frames":
                    if self.vision:
                        self.prepare_frames(self.select(target), args["timestamps"])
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
        if self.pinned is not None and self.pinned.get(str(row.id)) != str(row.task_id):
            raise ValueError("自动续答不能访问其他任务")
        return row

    def partial_label(self):
        partial = [
            progress(row) for row in self.videos() if row.id in self.touched and row.status != "READY"
        ]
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

    def note_sources(self, row):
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

    def record_summary(self, row, summary, records):
        body = summary.brief
        if row.status != "READY":
            body = f"仅概括已解析部分。{progress(row)}\n{body}"
        self.summaries.append(f"{row.title}\n{body}")
        for claim in summary.claims:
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
        if segment_type not in {"", "SUBTITLE", "ASR", "OCR", "FRAME_DESCRIPTION", "VIDEO_METADATA"}:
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
                    spec = {"mode": "range", "start": start, "end": end if end is not None else start + 1}
                requests.append((row, spec))
        require_all(requests, self.need)
        return targets

    def read(self, row, query="", start_ms=0, end_ms=None, segment_type=""):
        return self.read_many([row], query, start_ms, end_ms, segment_type)

    def read_many(self, rows, query, start_ms, end_ms, segment_type):
        targets = self.prepare_read(rows, start_ms, end_ms, segment_type)
        self.touched.update(row.id for row, _, _ in targets)
        return "\n".join(self._read(row, query, a, b, segment_type) for row, a, b in targets)

    def _read(self, row, query, start_ms, end_ms, segment_type):
        limit = 8 if query else 40
        hits = SegmentRepository().evidence(
            self.conversation_id,
            row.task_id,
            start_ms=start_ms,
            end_ms=end_ms,
            segment_type=segment_type,
            limit=None if query else limit + 1,
        )
        lines = [f"视频 {row.id} | {progress(row)}"]
        result = search(hits, query, trace=self.trace) if query else None
        retrieval(row.id, query, start_ms, end_ms, segment_type, hits, result)
        if result:
            hits = result.hits
            lines.append(result.status)
        for sid, kind, start, end, content in hits[:limit]:
            key = f"S{len(self.seen) + 1:04}"
            self.seen[key] = Cue(key, start / 1000, end / 1000, content[:1200])
            self.record(row, key, kind, start, end, sid)
            lines.extend([f"{kind} segment_id={sid}", self.seen[key].render()])
        if not hits:
            lines.append("没有匹配的已解析资料。")
        if len(hits) > limit:
            lines.append("仅显示部分片段，请缩小时间范围。")
        return "\n".join(lines)
