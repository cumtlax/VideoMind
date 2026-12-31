"""按原片时间组织字幕、语音转写、画面描述和 OCR 证据。"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from videomind.config import setting
from videomind.storage.repositories import SegmentRepository, VideoRepository
from videomind.video.media import Cue
from videomind.video.online import OnlineVideo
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


def _gaps(cues, start_ms, end_ms):
    """合并重叠字幕，仅扫描连续静默区间。全静音的短片也保留候选帧。"""
    cursor = start_ms
    gaps = []
    for cue in sorted(cues, key=lambda c: c.start):
        left = max(start_ms, round(cue.start * 1000))
        right = min(end_ms, round(cue.end * 1000))
        if right <= cursor or right <= left:
            continue
        if left - cursor >= 12000:
            gaps.append((cursor, left))
        cursor = right
    if end_ms - cursor >= 12000 or (cursor == start_ms and end_ms > cursor):
        gaps.append((cursor, end_ms))
    return gaps


def _preview(path, start, length):
    # 每秒只保留 32×18 RGB 缩略图，最多处理当前 90 秒分段。
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path.resolve()),
        "-t", str(length), "-map", "0:v:0", "-vf", "fps=1:start_time=0:round=up,scale=32:18",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], capture_output=True, timeout=35, check=True)
    size = 32 * 18 * 3
    if not result.stdout or len(result.stdout) % size:
        raise ValueError("视频预览不完整")
    return [result.stdout[i:i + size] for i in range(0, len(result.stdout), size)]


def _distance(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def _select(previews, origin, gaps, limit):
    # 同时考虑全局差异和时间覆盖。过滤近黑、近白场及一闪而过的转场。
    samples = []
    for i, image in enumerate(previews):
        t = origin + i
        if not any(a <= t * 1000 < b for a, b in gaps):
            continue
        if max(image) < 18 or min(image) > 242:
            continue
        if 0 < i < len(previews) - 1:
            before, after = previews[i - 1], previews[i + 1]
            if _distance(before, after) < 7 and _distance(before, image) > 35:
                continue
        # 连续相似帧用中间帧代表，尽量避开转场边界。
        if samples and t == samples[-1][-1][0] + 1 and _distance(samples[-1][0][1], image) < 7:
            samples[-1].append((t, image))
        else:
            samples.append([(t, image)])
    if not samples:
        return []
    samples = [run[len(run) // 2] for run in samples]
    chosen = [samples[0]]
    nearest = {t: float("inf") for t, _ in samples}
    while len(chosen) < limit:
        candidates = []
        for t, image in samples:
            spacing = min(abs(t - prev) for prev, _ in chosen)
            if spacing < 2:
                nearest[t] = 0
                continue
            if nearest[t] < 7:
                continue
            diff = nearest[t] = min(nearest[t], _distance(image, chosen[-1][1]))
            if diff >= 7:
                candidates.append((diff * min(1, spacing / 8), spacing, t, image))
        if not candidates:
            break
        _, _, t, image = max(candidates)
        chosen.append((t, image))
    return sorted(t for t, _ in chosen)


def visual_samples(cues, start_ms, end_ms, source=None):
    gaps = _gaps(cues, start_ms, end_ms)
    if not gaps:
        return []
    step = REQUEST_SECONDS * 1000
    fallback = [
        (a + min(a + step, right)) / 2000
        for left, right in gaps for a in range(left, right, step)
        if right - a >= 5000 or a == left
    ]
    limit = min(8, setting("VISUAL_FRAMES_PER_PART", 4, 1))
    # 从每个区间实际画面选择。预览不可用时退回时间中点，不影响人工指定时间抽帧。
    if len(fallback) > limit:
        fallback = [fallback[int((i + .5) * len(fallback) / limit)] for i in range(limit)]
    start, end = gaps[0][0] / 1000, gaps[-1][1] / 1000
    if end - start < 3:
        return fallback

    def pick(path, offset):
        previews = _preview(path, offset, end - start)
        if len(previews) < end - start - 1:
            raise ValueError("预览长度不足")
        return _select(previews, start, gaps, limit) or fallback

    try:
        if isinstance(source, OnlineVideo):
            return source.sample_section(start, end, pick)
        if isinstance(source, Path) and source.is_file():
            return pick(source, start)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning("关键帧预览失败，使用区间中点 %s", type(exc).__name__)
    return fallback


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


def frame_evidence(row, times, *, toolbar=False):
    """按需采集画面，将描述和 OCR 分开存储、建索引。"""
    video = VideoRepository().get(row.id)
    segments = SegmentRepository()
    for t, path, description, ocr in analyze_frames(video, times, interactive=True, toolbar=toolbar):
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
        yield t, f"画面描述：{description}  OCR：\n{label}"
