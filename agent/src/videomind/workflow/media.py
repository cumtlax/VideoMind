"""视频来源检查、媒体探测、字幕获取和画面抽取。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from videomind.config import asr_model
from videomind.video.media import InvalidMedia, read_srt, track_rank
from videomind.video.online import OnlineVideo
from videomind.video.prepare import streams, subtitles


@dataclass(frozen=True)
class MediaInfo:
    source: Path | OnlineVideo
    duration_ms: int | None
    has_audio: bool
    has_video: bool
    metadata: dict[str, Any]


def _sidecar_candidates(path: Path):
    """同名 SRT 优先，其余按中英文标签选择，兼容 video/ 与 subtitles/ 分开放置。"""
    folders = [path.parent]
    if path.parent.name.lower() == "video":
        folders.append(path.parent.parent / "subtitles")
    for folder in folders:
        candidate = folder / path.with_suffix(".srt").name
        if candidate.is_file():
            yield candidate
    choices = [
        f
        for d in folders
        if d.is_dir()
        for f in d.iterdir()
        if f.is_file() and f.stem.startswith(path.stem + ".") and f.suffix.lower() in (".srt", ".txt")
    ]
    ranked = []
    for item in choices:
        rank = track_rank(item.stem[len(path.stem) + 1 :])
        if rank is not None:
            ranked.append((rank, item.suffix.lower() != ".srt", item))
    for _, _, candidate in sorted(ranked):
        yield candidate


def _read_sidecar(path: Path):
    for candidate in _sidecar_candidates(path):
        try:
            cues = read_srt(candidate)
        except ValueError:
            if candidate.suffix.lower() == ".txt":
                continue
            raise
        if cues:
            return candidate, cues
    return None, []


def sidecar(path: Path) -> Path | None:
    """任务指纹与实际解析使用同一份非空字幕。"""
    return _read_sidecar(path)[0]


class MediaProcessor:
    """只负责媒体输入和原始资料获取，不负责业务状态和向量索引。"""

    subtitle_suffixes = frozenset({".srt", ".txt"})

    def inspect(self, source: str | Path) -> MediaInfo:
        if isinstance(source, OnlineVideo):
            info = source.metadata()
            duration = info.get("duration")
            formats = info.get("formats") or [info]
            # 未声明编码时仍交给下载器探测；明确只有音频的链接不请求截图。
            return MediaInfo(
                source, round(duration * 1000) if duration else None,
                any(fmt.get("acodec") != "none" for fmt in formats),
                any(fmt.get("vcodec") != "none" for fmt in formats),
                {"title": info.get("title")},
            )
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"找不到视频文件：{path}")
        if path.suffix.lower() in self.subtitle_suffixes:
            cues = read_srt(path)
            duration = round(cues[-1].end * 1000) if cues else 0
            return MediaInfo(path, duration, bool(cues), False, {"format": "srt"})
        info = streams(path)
        raw_duration = info.get("format", {}).get("duration")
        duration = round(float(raw_duration) * 1000) if raw_duration else None
        tracks = info.get("streams", [])
        return MediaInfo(
            path,
            duration,
            any(row.get("codec_type") == "audio" for row in tracks),
            any(row.get("codec_type") == "video" for row in tracks),
            {"ffprobe": info},
        )

    def subtitles(
        self,
        source: str | Path,
        *,
        explicit: str | Path | None = None,
        model_name: str | None = None,
        check=None,
    ):
        if isinstance(source, OnlineVideo):
            return source.subtitles(explicit, "auto", model_name or asr_model(), check=check)[0]
        path = Path(source).expanduser().resolve()
        if explicit:
            cues = read_srt(Path(explicit).expanduser().resolve())
            if not cues:
                raise InvalidMedia(f"字幕为空 {Path(explicit).name}")
            return cues
        if path.suffix.lower() in self.subtitle_suffixes:
            cues = read_srt(path)
            if not cues:
                raise InvalidMedia(f"字幕为空 {path.name}")
            return cues
        _, cues = _read_sidecar(path)
        if cues:
            return cues
        cues, _ = subtitles(path, model_name=model_name, allow_silent=True, check=check)
        return cues
