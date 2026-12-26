"""把字幕和语音转写转换为带来源时间的内容片段。"""

from __future__ import annotations

from dataclasses import dataclass

from videomind.storage.repositories import SegmentRepository, VideoRepository
from videomind.video.media import Cue
from videomind.video.vision import analyze_frames
from videomind.workflow.index import IndexService


@dataclass(frozen=True)
class SegmentDraft:
    segment_type: str
    start_ms: int
    end_ms: int
    content: str
    confidence: float | None = None
    frame_path: str | None = None
    is_generated: bool = False
    metadata: dict | None = None


class ContentAnalyzer:
    """负责内容分析，不负责持久化和任务状态。"""

    def transcript_segments(self, cues: list[Cue]) -> list[SegmentDraft]:
        # 原文按单条时间戳保存，邻接扩展留给检索层，避免把 16 秒字幕合成一个时间点。
        return [
            SegmentDraft(
                "ASR",
                round(cue.start * 1000),
                round(cue.end * 1000),
                cue.text.strip(),
                metadata={"cue_ids": [cue.id]},
            )
            for cue in cues
            if cue.text.strip()
        ]


def frame_evidence(row, times):
    """按需采集画面，将描述和 OCR 分开存储、建索引。"""
    video = VideoRepository().get(row.id)
    segments = SegmentRepository()
    for t, path, description, ocr in analyze_frames(video, times):
        ms = round(t * 1000)
        part = segments.part_for_time(row.task_id, ms)
        if part:
            records = [
                (kind, ms, ms + 1, text, path, None, True, None, {"origin": origin}, None)
                for kind, text, origin in (
                    ("FRAME_DESCRIPTION", description, "aliyun-vlm"),
                    ("OCR", ocr, "aliyun-ocr"),
                )
                if text
            ]
            ids = segments.write_batch(row.id, part, records)
            if ids:
                IndexService().index(ids, [r[3] for r in records])
        yield t, f"画面描述：{description}  OCR：{ocr or '未识别到文字'}"
