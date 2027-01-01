"""视频解析 Workflow 的顺序编排。"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from openai import OpenAIError

from videomind.config import asr_model, setting
from videomind.runtime.model import service_error
from videomind.runtime.observability import span
from videomind.storage.database import DatabaseError
from videomind.storage.models import VideoRecord
from videomind.storage.repositories import (
    PartRepository,
    SegmentRepository,
    TaskRepository,
)
from videomind.video.media import stamp
from videomind.video.online import OnlineVideo
from videomind.video.segments import Segments
from videomind.video.transcription import BlockError
from videomind.workflow.analyzer import (
    ContentAnalyzer,
    SegmentDraft,
    visual_samples,
    visual_segments,
)
from videomind.workflow.index import IndexService
from videomind.workflow.media import MediaInfo, MediaProcessor


@dataclass(frozen=True)
class WorkflowResult:
    task_id: UUID
    video_id: UUID
    status: str
    total_parts: int
    completed_parts: int
    segment_count: int
    indexed_count: int


def _gap_samples(times, gaps):
    """优先核实转写失败的短区间，仍遵守每段的取帧预算。"""
    limit = min(8, setting("VISUAL_FRAMES_PER_PART", 4, 1))
    selected = []
    for a,b in gaps:
        if len(selected) == limit:
            break
        selected.append(next((t for t in times if a <= t*1000 < b), (a+b)/2000))
    return sorted(list(dict.fromkeys([*selected, *times]))[:limit])


def _gap_warning(number, gaps, drafts):
    if not gaps:
        return None
    intervals = "、".join(f"{stamp(a/1000)}–{stamp(b/1000)}" for a,b in gaps[:3])
    if len(gaps)>3:
        intervals += f"等 {len(gaps)} 处"
    covered = sum(any(d.segment_type in {"FRAME_DESCRIPTION","OCR"} and a <= d.start_ms < b
                      for d in drafts) for a,b in gaps)
    detail = (f"已用画面补充 {covered}/{len(gaps)} 处，无法确认对应原话。" if covered
              else "该处缺少语音资料，未取得对应画面。")
    return f"第 {number+1} 段 {intervals} 语音识别失败（HTTP 400），{detail}"


class VideoWorkflow:
    """按来源检查、内容分析、分段保存和索引的顺序处理一个视频。

    Worker 负责队列投递确认和失败重试。重复执行时复用已完成的分段。
    """

    PART_MS = 90_000

    def __init__(
        self,
        *,
        media: MediaProcessor | None = None,
        analyzer: ContentAnalyzer | None = None,
        indexer: IndexService | None = None,
        tasks: TaskRepository | None = None,
        parts: PartRepository | None = None,
        segments: SegmentRepository | None = None,
    ):
        self.media = media or MediaProcessor()
        self.analyzer = analyzer or ContentAnalyzer()
        self.indexer = indexer or IndexService()
        self.on_commit = None
        self.tasks = tasks or TaskRepository()
        self.parts = parts or PartRepository()
        self.segments = segments or SegmentRepository()

    def _part_ranges(self, duration_ms: int):
        return [
            (start, min(start + self.PART_MS, duration_ms)) for start in range(0, duration_ms, self.PART_MS)
        ]

    def run(
        self,
        source: str | Path | OnlineVideo,
        *,
        video_id: UUID,
        task_id: UUID,
        subtitle: str | Path | None = None,
        refresh: bool = False,
        model_name: str | None = None,
    ) -> WorkflowResult:
        self.tasks.update(
            task_id,
            status="PROCESSING",
            current_stage="PREPARING",
            started_at=datetime.now(UTC),
            error_message=None,
        )
        info: MediaInfo = self.media.inspect(source)
        if isinstance(self.tasks, TaskRepository):
            self.tasks.set_media_info(video_id, info.metadata.get("title"), info.duration_ms)
        if isinstance(self.tasks, TaskRepository) and not self.tasks.progress(task_id):
            return WorkflowResult(task_id, video_id, "CANCELLED", 0, 0, 0, 0)
        self.tasks.update(task_id, current_stage="ACQUIRING")
        cues = self.media.subtitles(source, explicit=subtitle, model_name=model_name or asr_model(), refresh=refresh)
        stream = isinstance(cues, Segments)
        visual = info.has_video and os.getenv("DASHSCOPE_VISION_ENABLED", "").strip().lower() in {"true", "1", "yes"}
        if stream and visual and not info.has_audio:
            cues = []
            stream = False
        duration = (
            round(cues.duration * 1000)
            if stream
            else info.duration_ms or max((round(c.end * 1000) for c in cues), default=0)
        )
        if duration <= 0:
            raise ValueError("无法确定有效时长")
        if not stream and cues and all(c.start * 1000 >= duration for c in cues):
            raise ValueError("字幕时间完全超出媒体时长，请核对来源")
        ranges = self._part_ranges(duration)
        video = VideoRecord(video_id, info.source.url if isinstance(info.source, OnlineVideo) else str(info.source),
                            "ONLINE" if isinstance(info.source, OnlineVideo) else "LOCAL",
                            info.metadata.get("title") or "", str(info.source) if isinstance(info.source,Path) else None, duration)
        analysis_stage = "TRANSCRIBING" if stream else "READING_SUBTITLES"
        self.tasks.update(task_id, current_stage=analysis_stage, total_parts=len(ranges))
        completed = indexed = count = 0
        vision_warning = None
        warnings = []
        by_part = {}
        coverage = {}
        if not stream:
            for cue in cues:
                if cue.start * 1000 < duration:
                    if cue.end * 1000 > duration:
                        cue = replace(cue, end=duration / 1000)
                    first = round(cue.start * 1000) // self.PART_MS
                    by_part.setdefault(first, []).append(cue)
                    for i in range(first, (round(cue.end * 1000)-1)//self.PART_MS+1):
                        coverage.setdefault(i, []).append(cue)
        def stop_reason():
            if not isinstance(self.tasks, TaskRepository):
                return None
            task = self.tasks.progress(task_id)
            if not task:
                return "CANCELLED"
            if task.status in ("CANCELLED", "PAUSED"):
                return task.status
            return None

        workers = min(4, setting("ASR_CONCURRENCY", 2, 1)) if stream and not cues.remote else 1
        queue = {}
        pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

        def transcribe(index):
            with span("transcribe", part_number=index,task_id=task_id) as meta:
                rows = cues.cached(index)
                meta["reused"] = rows is not None
                return rows if rows is not None else cues.transcribe(index)

        deferred = []
        failures = []

        def schedule():
            for number in range(len(ranges)):
                yield number, False
            for number in deferred:
                yield number, True

        try:
            for number, retry in schedule():
                start, end = ranges[number]
                if reason := stop_reason():
                    return WorkflowResult(task_id, video_id, reason, len(ranges), completed, count, indexed)
                existing = self.parts.get(task_id, number) if hasattr(self.parts, "get") else None
                if existing and existing[4] == "READY":
                    if len(existing) > 5 and existing[5]:
                        warnings.append(existing[5])
                    completed += 1
                    continue
                part_id = self.parts.create(task_id, video_id, number, start, end, status="PROCESSING")
                try:
                    self.tasks.update(task_id, current_stage=analysis_stage)
                    if stream:
                        if retry:
                            rows = cues.transcribe(number, compensate=True)
                        elif pool:
                            # 保持有界窗口，按原片顺序入库。只预取尚未处理的本地音频。
                            for idx in range(number, min(number + workers, len(ranges))):
                                if idx in queue:
                                    continue
                                if idx != number and hasattr(self.parts, "get"):
                                    saved = self.parts.get(task_id, idx)
                                    if saved and saved[4] == "READY":
                                        continue
                                queue[idx] = pool.submit(copy_context().run, transcribe, idx)
                            rows = queue.pop(number).result()
                        else:
                            rows = transcribe(number)
                    else:
                        rows = by_part.get(number, [])
                    if stream and (reason := stop_reason()):
                        return WorkflowResult(task_id, video_id, reason, len(ranges), completed, count, indexed)
                    drafts = self.analyzer.transcript_segments(rows)
                    gaps = cues.missing_audio.get(number, []) if stream else []
                    if visual:
                        # 外部字幕可能跨越 90 秒边界，上一段延续过来的字幕也算覆盖。
                        times = visual_samples(rows if stream else coverage.get(number, []), start, end, info.source)
                        if gaps:
                            times = _gap_samples(times, gaps)
                        if times:
                            self.tasks.update(task_id, current_stage="ANALYZING_FRAMES")
                            try:
                                samples = visual_segments(video, times)
                            except OpenAIError as exc:
                                if not drafts and not gaps:
                                    raise
                                samples = []
                                vision_warning = service_error(exc, "视觉模型") + "部分时段仅保留转写或字幕。"
                            except (OSError, ValueError) as exc:
                                if not gaps:
                                    raise
                                logging.getLogger(__name__).warning("缺口画面补查失败 %s",type(exc).__name__)
                                samples = []
                            described = {d.start_ms for d in samples if d.segment_type == "FRAME_DESCRIPTION"}
                            if samples and any(round(t * 1000) not in described for t in times):
                                vision_warning = "部分画面仅识别到文字，缺少画面描述。"
                            if reason := stop_reason():
                                return WorkflowResult(task_id, video_id, reason, len(ranges), completed, count, indexed)
                            drafts.extend(samples)
                    warning = _gap_warning(number, gaps, drafts)
                    if warning:
                        warnings.append(warning)
                    if number == 0 and isinstance(self.tasks, TaskRepository):
                        title = info.metadata.get("title") or getattr(info.source, "stem", None)
                        if title and (not isinstance(info.source, Path) or info.source.suffix.lower() != ".srt"):
                            drafts.append(SegmentDraft("VIDEO_METADATA", 0, 0, str(title)))
                    records = [
                        (
                            "SUBTITLE" if not stream and d.segment_type == "ASR" else d.segment_type,
                            d.start_ms,
                            d.end_ms,
                            d.content,
                            d.frame_path,
                            d.confidence,
                            d.is_generated,
                            None,
                            d.metadata,
                            None,
                        )
                        for d in drafts
                    ]
                    ids = self.segments.write_batch(video_id, part_id, records)
                    if self.indexer and ids:
                        self.tasks.update(task_id, current_stage="INDEXING")
                        try:
                            with span("index",task_id=task_id,part_number=number,count=len(ids)) as meta:
                                meta["indexed"] = self.indexer.index(ids, [d.content for d in drafts])
                                indexed += meta["indexed"]
                        except DatabaseError:
                            raise
                        except (ValueError, OSError, RuntimeError) as exc:
                            logging.getLogger(__name__).warning(
                                "任务 %s 分段 %s 向量索引不可用，保留 BM25（%s）",
                                task_id,
                                number,
                                type(exc).__name__,
                            )
                    self.parts.update(part_id, "READY", error_message=warning)
                    count += len(ids)
                    completed += 1
                    self.tasks.update(task_id, status="PARTIAL", completed_parts=completed)
                    if self.on_commit:
                        self.on_commit()
                except BlockError as exc:
                    self.parts.update(part_id, "FAILED", error_message=str(exc)[:360])
                    if retry:
                        failures.append((number, str(exc)))
                    else:
                        deferred.append(number)
                    continue
                except Exception as exc:
                    self.parts.update(part_id, "FAILED", error_message=type(exc).__name__)
                    raise
        finally:
            if pool:
                pool.shutdown(wait=True, cancel_futures=True)
        if failures:
            number, reason = failures[0]
            raise BlockError(f"第 {number + 1} 段补偿失败（共 {len(failures)} 段）：{reason}")
        if isinstance(self.segments, SegmentRepository):
            count = self.segments.count_for_task(task_id)
        if reason := stop_reason():
            return WorkflowResult(task_id, video_id, reason, len(ranges), completed, count, indexed)
        if warnings:
            if isinstance(self.segments, SegmentRepository):
                usable = self.segments.count_content(task_id)
            else:
                usable = count
            if not usable:
                raise BlockError("全部分段均缺少可用的语音或画面资料。" + warnings[0])
            vision_warning = " ".join(warnings[:3] + ([vision_warning] if vision_warning else []))
            if len(warnings)>3:
                vision_warning += f" 共 {len(warnings)} 段资料不完整。"
        self.tasks.update(
            task_id,
            status="READY",
            current_stage="READY",
            completed_parts=completed,
            finished_at=datetime.now(UTC),
            error_message="无字幕和音轨，可按需提问画面细节" if not stream and not cues and not visual else vision_warning,
        )
        return WorkflowResult(task_id, video_id, "READY", len(ranges), completed, count, indexed)
