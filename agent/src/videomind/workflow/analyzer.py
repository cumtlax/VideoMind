"""按原片时间组织字幕、语音转写、画面描述和 OCR 证据。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from videomind.storage.repositories import SegmentRepository, VideoRepository
from videomind.video.media import Cue
from videomind.video.transcription import REQUEST_SECONDS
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


def visual_samples(cues, start_ms, end_ms):
    """无字幕覆盖的时间窗口取中点，短尾段已有讲话时不额外抽帧。"""
    step = REQUEST_SECONDS * 1000
    times = []
    for left in range(start_ms, end_ms, step):
        right = min(end_ms, left + step)
        if right - left < 5000 and (times or cues):
            continue
        if not any(c.start * 1000 < right and c.end * 1000 > left for c in cues):
            times.append(((left + right) // 2) / 1000)
    return times


def visual_segments(video, times):
    """在当前分段提交前构造画面证据，图片描述和文字识别分开保存。"""
    drafts = []
    for t, path, description, ocr in analyze_frames(video, times):
        ms = round(t * 1000)
        for kind, text, origin in (
            ("FRAME_DESCRIPTION", description, "aliyun-vlm"),
            ("OCR", ocr, "aliyun-ocr"),
        ):
            if text and text.strip():
                drafts.append(
                    SegmentDraft(
                        kind,
                        ms,
                        ms + 1,
                        text.strip(),
                        frame_path=path,
                        is_generated=True,
                        metadata={"origin": origin, "sample": "no_speech"},
                    )
                )
    if {r.start_ms for r in drafts} != {
        round(t * 1000) for t in times
    }:
        raise ValueError("未能取得全部采样画面，请检查视频来源或视觉服务")
    return drafts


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


class ScreenText(str):
    """纯 OCR 观察。保留字符串接口，但不能升级为视觉描述。"""


def frame_evidence(row, times):
    """按需采集画面，将描述和 OCR 分开存储、建索引。"""
    video = VideoRepository().get(row.id)
    segments = SegmentRepository()
    for t, path, description, ocr in analyze_frames(video, times, interactive=True):
        ms = round(t * 1000)
        part = segments.part_for_time(row.task_id, ms)
        if part:
            records = [
                (
                    kind,
                    ms,
                    ms + 1,
                    text,
                    path,
                    None,
                    True,
                    None,
                    {"origin": origin},
                    None,
                )
                for kind, text, origin in (
                    ("FRAME_DESCRIPTION", description, "aliyun-vlm"),
                    ("OCR", ocr, "aliyun-ocr"),
                )
                if text
            ]
            ids = segments.write_batch(row.id, part, records)
            if ids:
                try:
                    IndexService().index(ids, [r[3] for r in records])
                except (ValueError, RuntimeError, OSError) as exc:
                    logging.getLogger(__name__).warning("画面向量暂不可用，保留原始证据 (%s)", type(exc).__name__)
        if not description:
            yield t, ScreenText(ocr)
            continue
        label = "文字识别不可用，画面文字未经独立核实" if ocr is None else ocr or "未识别到文字"
        yield t, f"画面描述：{description}  OCR：{label}"
