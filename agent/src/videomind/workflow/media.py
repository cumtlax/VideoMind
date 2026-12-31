"""视频来源检查、媒体探测、字幕获取和画面抽取。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from videomind.config import asr_model
from videomind.video.captions import track_rank
from videomind.video.media import read_srt
from videomind.video.online import OnlineVideo
from videomind.video.prepare import streams, subtitles


@dataclass(frozen=True)
class MediaInfo:
    source: Path | OnlineVideo
    duration_ms: int | None
    has_audio: bool
    has_video: bool
    metadata: dict[str, Any]


def sidecar(path: Path):
    """同名 SRT 优先，其余按中英文标签选择，兼容 video/ 与 subtitles/ 分开放置。"""
    folders = [path.parent]
    if path.parent.name.lower() == "video":
        folders.append(path.parent.parent / "subtitles")
    for folder in folders:
        candidate = folder / path.with_suffix(".srt").name
        if candidate.is_file():
            return candidate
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
    for _, is_text, candidate in sorted(ranked):
        if is_text:
            try:
                read_srt(candidate)
            except ValueError:
                continue
        return candidate
    return None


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
        refresh: bool = False,
    ):
        if isinstance(source, OnlineVideo):
            return source.subtitles(explicit, "auto", model_name or asr_model(), incremental=True)[0]
        path = Path(source).expanduser().resolve()
        if explicit:
            return read_srt(Path(explicit).expanduser().resolve())
        if path.suffix.lower() in self.subtitle_suffixes:
            return read_srt(path)
        track = sidecar(path)
        if track:
            return read_srt(track)
        cues, _ = subtitles(path, model_name=model_name, refresh=refresh, incremental=True, allow_silent=True)
        return cues
