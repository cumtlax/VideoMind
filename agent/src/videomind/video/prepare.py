"""本地字幕提取、语音转写和场景采样。"""
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from videomind.storage import cache
from videomind.video.captions import track_rank
from videomind.video.media import read_srt
from videomind.video.segments import Segments, duration_of
from videomind.video.transcription import transcribe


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


def subtitles(video, explicit=None, model_name="fun-asr-realtime", refresh=False, *, workspace=None,
              incremental=False, allow_silent=False):
    sidecar = explicit or video.with_suffix(".srt")
    if explicit or sidecar.is_file():
        return read_srt(sidecar), sidecar
    folder = workspace or cache_dir(video)
    embedded = folder / "embedded.srt"
    speech = folder / f"cloud-v1-{model_name}.srt"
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
        transcribe(audio, output, model_name)
        cues = read_srt(output)
        output.replace(speech)
        cache.record(folder.name,"字幕")
        return cues, speech


def scan(video, duration):
    # 每秒两张低分辨率 RGB 缩略图，逐段处理，按近期保留画面计算差异。
    size = 64 * 36 * 3
    last = None
    times = []
    for offset in range(0, math.ceil(duration), 120):
        result = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(offset), "-i", str(video.resolve()),
            "-t", "120", "-map", "0:v:0", "-vf", "fps=2:round=up,scale=64:36",
            "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"
        ], capture_output=True, check=False, timeout=180)
        if result.returncode:
            raise ValueError("场景扫描失败，请检查视频流")
        for i in range(0, len(result.stdout), size):
            thumb = result.stdout[i:i+size]
            t = offset + i // size / 2
            if len(thumb) != size or t >= duration:
                continue
            if last is not None:
                delta = sum(abs(a-b) for a, b in zip(last, thumb)) / size
                if delta < 0.6 or (delta < 1.8 and t - times[-1] < 30):
                    continue
            times.append(t)
            last = thumb
    if not times:
        raise ValueError("未检测到可用画面")
    return times


def scene_times(video, refresh=False, *, cached_only=False):
    path = cache_dir(video) / "scenes.json"
    if path.exists() and not refresh:
        try:
            times = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(times, list) and times and all(
                isinstance(t, (float, int)) and 0 <= t < 360000 for t in times
            ):
                return times
        except ValueError:
            pass
    if cached_only:
        return []
    duration = float(streams(video)["format"].get("duration", "0"))
    if not 0 < duration < 360000:
        raise ValueError("无法确定有效视频时长")
    times = scan(video, duration)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "scenes.json"
        staged.write_text(json.dumps(times), encoding="utf-8")
        staged.replace(path)
    return times
