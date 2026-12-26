"""把字幕和关键画面转换为带来源时间的 v24 内容片段。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from videomind.video.media import Cue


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

    def frame_segments(self, frame_paths: list[tuple[float, str]]) -> list[SegmentDraft]:
        return [
            SegmentDraft(
                "FRAME_DESCRIPTION",
                round(seconds * 1000),
                round(seconds * 1000),
                f"视频关键画面，文件位于 {Path(path)}",
                frame_path=str(path),
                is_generated=True,
                metadata={"sampled_at_ms": round(seconds * 1000)},
            )
            for seconds, path in frame_paths
        ]
