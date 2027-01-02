"""按原片时间组织字幕、语音转写、画面描述和 OCR 证据。"""

from __future__ import annotations

import logging
import subprocess

from videomind.config import setting
from videomind.rag.embedding import IndexService
from videomind.storage.models import SegmentDraft
from videomind.storage.repositories import SegmentRepository, VideoRepository
from videomind.utils import sample
from videomind.video.online import OnlineVideo
from videomind.video.transcription import REQUEST_SECONDS
from videomind.video.vision import analyze_frames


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


def visual_timeline(rows, duration_ms, limit=10):
    """按实际时间分布选画面，保留同帧 OCR 和少量 ASR，不把短转写当成完整解说。"""
    frames = [r for r in rows if r[1] == "FRAME_DESCRIPTION"]
    if not frames or any(r[1] == "SUBTITLE" for r in rows):
        return None
    speech = [r for r in rows if r[1] == "ASR"]
    if speech and (not duration_ms or len(speech) > 8 or sum(len(r[4]) for r in speech) > 160
                   or sum(max(0, r[3]-r[2]) for r in speech) > duration_ms * 0.12):
        return None
    frames.sort(key=lambda r: r[2])
    picked = [frames[0]]
    if limit > 1 and frames[-1][2] != frames[0][2]:
        picked.append(frames[-1])
    remaining = {r[2]:r for r in frames if r[2] not in (frames[0][2], frames[-1][2])}
    while remaining and len(picked) < limit:
        t = max(remaining, key=lambda t: min(abs(t-r[2]) for r in picked))
        picked.append(remaining.pop(t))
    times = {r[2] for r in picked}
    return sorted([*picked, *speech, *(r for r in rows if r[1] == "OCR" and r[2] in times)], key=lambda r:r[2])


def visual_samples(cues, start_ms, end_ms, source=None, missing=()):
    gaps = _gaps(cues, start_ms, end_ms)
    if not gaps and not missing:
        return []
    step = REQUEST_SECONDS * 1000
    times = [
        (a + min(a + step, right)) / 2000
        for left, right in gaps for a in range(left, right, step)
        if right - a >= 5000 or a == left
    ]
    limit = min(8, setting("VISUAL_FRAMES", 4, 1))
    priority = [(a + b) / 2 for a, b in missing]
    times = [t for t in times if not any(a <= t <= b for a, b in missing)]
    times = sorted(priority[:limit] + (sample(times, limit - len(priority)) if len(priority) < limit else []))
    if isinstance(source, OnlineVideo) and len(times) > 1:
        try:
            start = max(start_ms / 1000, times[0] - 2) if missing else gaps[0][0] / 1000
            end = min(end_ms / 1000, times[-1] + 2) if missing else gaps[-1][1] / 1000
            source.cache_section(start, end, times)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.getLogger(__name__).warning("批量抽帧失败，按时间点重试 %s", type(exc).__name__)
    return times


def _frame_drafts(t, path, description, ocr, *, sampled=False):
    ms = round(t * 1000)
    for kind, text, origin in (
        ("FRAME_DESCRIPTION", description, "aliyun-vlm"),
        ("OCR", ocr, "aliyun-ocr"),
    ):
        if text and text.strip():
            metadata = {"origin": origin}
            if sampled:
                metadata["sample"] = "no_speech"
            yield SegmentDraft(kind, ms, ms + 1, text.strip(), frame_path=path, is_generated=True, metadata=metadata)


def visual_segments(video, times):
    """保存自动采样的画面描述和 OCR，按需抽帧不进入全片摘要。"""
    drafts = [draft for frame in analyze_frames(video, times) for draft in _frame_drafts(*frame, sampled=True)]
    if {r.start_ms for r in drafts} != {round(t * 1000) for t in times}:
        raise ValueError("未能取得全部采样画面，请检查视频来源或视觉服务")
    return drafts


class ScreenText(str):
    """纯 OCR 观察。保留字符串接口，但不能升级为视觉描述。"""


def frame_evidence(row, times):
    """按需采集画面，将描述和 OCR 分开存储、建索引。"""
    video = VideoRepository().get(row.id)
    segments = SegmentRepository()
    for t, path, description, ocr in analyze_frames(video, times, interactive=True):
        records = list(_frame_drafts(t, path, description, ocr))
        ids = segments.write_batch(row.id, row.task_id, records)
        if ids:
            try:
                IndexService().index(ids, [r.content for r in records])
            except (ValueError, RuntimeError, OSError) as exc:
                logging.getLogger(__name__).warning("画面向量暂不可用，保留原始证据 (%s)", type(exc).__name__)
        if not description:
            yield t, ScreenText(ocr)
            continue
        label = "文字识别不可用，画面文字未经独立核实" if ocr is None else ocr or "未识别到文字"
        yield t, f"画面描述：{description}  OCR：\n{label}"
