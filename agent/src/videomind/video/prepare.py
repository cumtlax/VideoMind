"""本地字幕提取、媒体转换和语音转写。"""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from videomind.config import asr_model
from videomind.storage import cache
from videomind.video.captions import track_rank
from videomind.video.media import read_srt
from videomind.video.segments import Segments, duration_of
from videomind.video.transcription import ASR_VERSION, transcribe


def cache_dir(video):
    return cache.folder("videos", cache.local_key(video))


def streams(video):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type:stream_tags=language:format=duration",
        "-of", "json", str(video.resolve())
    ], capture_output=True, check=False, timeout=30)
    if result.returncode:
        raise ValueError("ffprobe 无法读取媒体文件")
    return json.loads(result.stdout)


def convert(video, args, output):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video.resolve()),
        *args, str(output)
    ], capture_output=True, check=False, timeout=3600)
    return result.returncode == 0 and output.exists() and output.stat().st_size > 0


def subtitles(video, explicit=None, model_name=None, refresh=False, *, workspace=None, asr_folder=None,
              incremental=False, allow_silent=False):
    sidecar = explicit or video.with_suffix(".srt")
    if explicit or sidecar.is_file():
        return read_srt(sidecar), sidecar
    model_name = model_name or asr_model()
    folder = workspace or cache_dir(video)
    embedded = folder / "embedded.srt"
    speech = folder / f"cloud-{ASR_VERSION}-{model_name}.srt"
    if not refresh:
        for cached in (embedded, speech):
            if cached.is_file():
                try:
                    cues=read_srt(cached)
                    cache.record(folder.name,"字幕",True)
                    return cues,cached
                except ValueError:
                    pass
    info = streams(video)
    tracks = info["streams"]
    with (TemporaryDirectory(dir=folder) if workspace else cache.temporary()) as tmp:
        output = Path(tmp) / "result.srt"
        language = next((s.get("tags",{}).get("language") for s in tracks if s["codec_type"]=="audio"),None)
        candidates = []
        for stream in tracks:
            if stream["codec_type"] == "subtitle":
                rank = track_rank(stream.get("tags",{}).get("language"), language)
                if rank is not None:
                    candidates.append((rank,stream["index"],stream))
        for _, _, track in sorted(candidates):
            if convert(video, ["-map", f"0:{track['index']}", "-c:s", "srt"], output):
                try:
                    cues = read_srt(output)
                except ValueError:
                    continue
                output.replace(embedded)
                cache.record(folder.name,"字幕")
                return cues, embedded
        if not any(s["codec_type"] == "audio" for s in tracks):
            if allow_silent and any(s["codec_type"]=="video" for s in tracks):
                return [], None
            raise ValueError("没有可用字幕或音轨，请提供同名 SRT 字幕")
        if incremental:
            duration = duration_of(info.get("format", {}).get("duration"))
            if duration:
                parts = Segments(video, folder, duration, model_name, refresh)
                return parts, parts.folder
            print("媒体时长未知，改用整条音轨转写。", file=sys.stderr)
        audio = Path(tmp) / "audio.wav"
        if not convert(video, ["-map", "0:a:0", "-ac", "1", "-ar", "16000"], audio):
            raise ValueError("FFmpeg 提取音频失败")
        transcribe(audio, output, model_name, folder=asr_folder or folder)
        cues = read_srt(output)
        output.replace(speech)
        cache.record(folder.name,"字幕")
        return cues, speech
