"""从本地媒体、原始字幕和项目转写缓存读取可追溯的题源。"""

from dataclasses import dataclass
from pathlib import Path

from videomind.config import asr_model
from videomind.storage import cache
from videomind.video.segments import Segments
from videomind.workflow.media import MediaProcessor


@dataclass
class Video:
    key: str
    path: Path
    duration_ms: int
    evidence: dict
    origin: str


def load_video(root, key, transcribe=False):
    files = sorted(
        p
        for p in root.glob(f"{key}_*/video/*")
        if p.suffix.lower() in {".mp4", ".webm", ".mkv", ".mov", ".avi"}
    )
    media = MediaProcessor()
    tracks = [(p, media.inspect(p)) for p in files]
    if len(tracks) > 1:
        tracks = [(p, m) for p, m in tracks if m.has_audio and m.has_video]
    if len(tracks) != 1:
        raise ValueError(f"{key} 无法确定唯一视频，请检查 video 文件夹")
    path, info = tracks[0]
    if not info.has_video or not info.duration_ms:
        raise ValueError(f"{key} 缺少画面或时长")
    track = media.subtitles(path, model_name=asr_model())
    origin = "SUBTITLE"
    if isinstance(track, Segments):
        origin = "ASR"
        rows = []
        with cache.lock("videos-" + track.key):
            for i in range(track.count):
                cues = track.cached(i)
                if cues is None:
                    if not transcribe:
                        raise ValueError(f"{key} 缺少转写，请先解析或使用 --transcribe")
                    cues = track.transcribe(i)
                rows.extend(cues)
    else:
        rows = track
    evidence = {}
    for n, cue in enumerate(rows, 1):
        start, end = round(cue.start * 1000), min(info.duration_ms, round(cue.end * 1000))
        if not (0 <= start < end and cue.text.strip()):
            raise ValueError(f"{key} 字幕 {n} 时间或正文异常")
        evidence[f"{key}S{n:04}"] = {
            "video_id": key,
            "type": origin,
            "start_ms": start,
            "end_ms": end,
            "text": cue.text,
        }
    if not evidence:
        raise ValueError(f"{key} 无可引用的字幕或转写")
    return Video(key, path, info.duration_ms, evidence, origin)
