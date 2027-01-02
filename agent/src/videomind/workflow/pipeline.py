"""视频解析 Workflow：整片一次处理，不分段。"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from openai import OpenAIError

from videomind.config import asr_model
from videomind.rag.embedding import IndexService
from videomind.runtime.model import service_error
from videomind.runtime.observability import span
from videomind.storage.database import DatabaseError
from videomind.storage.models import SegmentDraft, VideoRecord
from videomind.storage.repositories import SegmentRepository, TaskRepository
from videomind.video.media import stamp
from videomind.video.online import OnlineVideo
from videomind.video.transcription import BlockError
from videomind.workflow.analyzer import visual_samples, visual_segments
from videomind.workflow.media import MediaInfo, MediaProcessor


@dataclass(frozen=True)
class WorkflowResult:
    task_id: UUID
    video_id: UUID
    status: str
    segment_count: int
    indexed_count: int


class VideoWorkflow:
    """按来源检查、内容分析、保存和索引的顺序处理一个视频。

    Worker 负责队列投递确认和失败重试。
    """

    def __init__(
        self,
        *,
        media: MediaProcessor | None = None,
        indexer: IndexService | None = None,
        tasks: TaskRepository | None = None,
        segments: SegmentRepository | None = None,
    ):
        self.media = media or MediaProcessor()
        self.indexer = indexer or IndexService()
        self.on_commit = None
        self.tasks = tasks or TaskRepository()
        self.segments = segments or SegmentRepository()

    def _stop_reason(self, task_id):
        if not isinstance(self.tasks, TaskRepository):
            return None
        task = self.tasks.progress(task_id)
        if not task:
            return "CANCELLED"
        if task.status in ("CANCELLED", "PAUSED"):
            return task.status
        return None

    def run(
        self,
        source: str | Path | OnlineVideo,
        *,
        video_id: UUID,
        task_id: UUID,
        subtitle: str | Path | None = None,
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
        if reason := self._stop_reason(task_id):
            return WorkflowResult(task_id, video_id, reason, 0, 0)
        self.tasks.update(task_id, current_stage="ACQUIRING")
        cues = self.media.subtitles(
            source, explicit=subtitle, model_name=model_name or asr_model(),
            check=lambda: bool(self._stop_reason(task_id)),
        )
        asr = bool(getattr(cues, "asr", False))
        visual = info.has_video and os.getenv("DASHSCOPE_VISION_ENABLED", "").strip().lower() in {"true", "1", "yes"}
        if asr and visual and not info.has_audio:
            cues = []
            asr = False
        duration = info.duration_ms or max((round(c.end * 1000) for c in cues), default=0)
        if duration <= 0:
            raise ValueError("无法确定有效时长")
        if not asr and cues and all(c.start * 1000 >= duration for c in cues):
            raise ValueError("字幕时间完全超出媒体时长，请核对来源")
        limit = duration / 1000
        gaps = getattr(cues, "gaps", ())
        cues = [
            replace(c, end=min(c.end, limit)) if c.end > limit else c
            for c in cues
            if c.start * 1000 < duration and min(c.end, limit) > c.start
        ]
        video = VideoRecord(
            video_id,
            info.source.url if isinstance(info.source, OnlineVideo) else str(info.source),
            "ONLINE" if isinstance(info.source, OnlineVideo) else "LOCAL",
            info.metadata.get("title") or "",
            str(info.source) if isinstance(info.source, Path) else None,
            duration,
        )
        analysis_stage = "TRANSCRIBING" if asr else "READING_SUBTITLES"
        self.tasks.update(task_id, current_stage=analysis_stage)
        kind = "ASR" if asr else "SUBTITLE"
        drafts = [
            SegmentDraft(kind, round(c.start * 1000), round(c.end * 1000), c.text.strip(), metadata={"cue_ids": [c.id]})
            for c in cues if c.text.strip()
        ]
        if reason := self._stop_reason(task_id):
            return WorkflowResult(task_id, video_id, reason, 0, 0)
        warning = None
        if visual:
            times = visual_samples(cues, 0, duration, info.source, gaps)
            if times:
                self.tasks.update(task_id, current_stage="ANALYZING_FRAMES")
                try:
                    samples = visual_segments(video, times)
                except OpenAIError as exc:
                    if not drafts:
                        raise
                    samples = []
                    warning = service_error(exc, "视觉模型") + "部分时段仅保留转写或字幕。"
                except (OSError, ValueError) as exc:
                    if not drafts:
                        raise
                    logging.getLogger(__name__).warning("画面补查失败 %s", type(exc).__name__)
                    samples = []
                    warning = "部分画面未能取得，仅保留转写或字幕。"
                drafts.extend(samples)
        if gaps:
            ranges = "、".join(f"{stamp(a)}–{stamp(b)}" for a, b in gaps)
            warning = f"语音识别失败：{ranges}。" + (warning or "")
        if reason := self._stop_reason(task_id):
            return WorkflowResult(task_id, video_id, reason, 0, 0)
        if not drafts:
            raise BlockError("视频缺少可用的语音或画面资料。")
        if isinstance(self.tasks, TaskRepository):
            title = info.metadata.get("title") or getattr(info.source, "stem", None)
            if title and (not isinstance(info.source, Path) or info.source.suffix.lower() != ".srt"):
                drafts.append(SegmentDraft("VIDEO_METADATA", 0, 0, str(title)))
        ids = self.segments.write_batch(video_id, task_id, drafts)
        indexed = 0
        if self.indexer and ids:
            self.tasks.update(task_id, current_stage="INDEXING")
            try:
                with span("index", task_id=task_id, count=len(ids)) as meta:
                    meta["indexed"] = self.indexer.index(ids, [d.content for d in drafts])
                    indexed = meta["indexed"]
            except DatabaseError:
                raise
            except (ValueError, OSError, RuntimeError) as exc:
                logging.getLogger(__name__).warning(
                    "任务 %s 向量索引不可用，保留 BM25（%s）", task_id, type(exc).__name__
                )
        if reason := self._stop_reason(task_id):
            return WorkflowResult(task_id, video_id, reason, len(ids), indexed)
        self.tasks.update(
            task_id,
            status="READY",
            current_stage="READY",
            finished_at=datetime.now(UTC),
            error_message=warning,
        )
        if self.on_commit:
            self.on_commit()
        return WorkflowResult(task_id, video_id, "READY", len(ids), indexed)
