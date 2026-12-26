"""视频解析 Workflow 的顺序编排。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from videomind.storage.database import DatabaseError
from videomind.storage.repositories import (
    PartRepository,
    SegmentRepository,
    TaskRepository,
)
from videomind.video.online import OnlineVideo
from videomind.video.segments import Segments
from videomind.workflow.analyzer import ContentAnalyzer, SegmentDraft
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
        model_name: str = "fun-asr-realtime",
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
        cues = self.media.subtitles(source, explicit=subtitle, model_name=model_name, refresh=refresh)
        stream = isinstance(cues, Segments)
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
        self.tasks.update(task_id, current_stage="TRANSCRIBING", total_parts=len(ranges))
        completed = indexed = count = 0
        by_part = {}
        if not stream:
            for cue in cues:
                if cue.start * 1000 < duration:
                    if cue.end * 1000 > duration:
                        cue = replace(cue, end=duration / 1000)
                    by_part.setdefault(round(cue.start * 1000) // self.PART_MS, []).append(cue)
        for number, (start, end) in enumerate(ranges):
            if (
                isinstance(self.tasks, TaskRepository)
                and self.tasks.progress(task_id).status == "CANCELLED"
            ):
                return WorkflowResult(
                    task_id, video_id, "CANCELLED", len(ranges), completed, count, indexed
                )
            existing = self.parts.get(task_id, number) if hasattr(self.parts, "get") else None
            if existing and existing[4] == "READY":
                completed += 1
                continue
            part_id = self.parts.create(task_id, video_id, number, start, end, status="PROCESSING")
            try:
                self.tasks.update(task_id, current_stage="TRANSCRIBING")
                if stream:
                    rows = cues.cached(number)
                    if rows is None:
                        rows = cues.transcribe(number)
                else:
                    rows = by_part.get(number, [])
                drafts = self.analyzer.transcript_segments(rows)
                if number == 0 and isinstance(self.tasks, TaskRepository):
                    title = info.metadata.get("title") or getattr(info.source, "stem", None)
                    if title and (
                        not isinstance(info.source, Path) or info.source.suffix.lower() != ".srt"
                    ):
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
                        indexed += self.indexer.index(ids, [d.content for d in drafts])
                    except DatabaseError:
                        raise
                    except (ValueError, OSError, RuntimeError) as exc:
                        logging.getLogger(__name__).warning(
                            "任务 %s 分段 %s 向量索引不可用，保留 BM25（%s）",
                            task_id,
                            number,
                            type(exc).__name__,
                        )
                self.parts.update(part_id, "READY")
                count += len(ids)
                completed += 1
                self.tasks.update(task_id, status="PARTIAL", completed_parts=completed)
                if self.on_commit:
                    self.on_commit()
            except Exception as exc:
                self.parts.update(part_id, "FAILED", error_message=type(exc).__name__)
                raise
        if isinstance(self.segments, SegmentRepository):
            count = self.segments.count_for_task(task_id)
        self.tasks.update(
            task_id,
            status="READY",
            current_stage="READY",
            completed_parts=completed,
            finished_at=datetime.now(UTC),
            error_message="无字幕和音轨，可用 --vision 按需查看画面" if not stream and not cues else None,
        )
        return WorkflowResult(task_id, video_id, "READY", len(ranges), completed, count, indexed)
