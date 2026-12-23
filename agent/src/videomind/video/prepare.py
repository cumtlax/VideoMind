"""本地字幕提取、语音转写和场景采样。"""
import hashlib
import json
import math
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from videomind.utils.sampling import sample
from videomind.video.media import extract, read_srt
from videomind.video.segments import Segments, duration_of
from videomind.video.transcription import transcribe


def cache_dir(video):
    stat = video.stat()
    identity = f"2:{video.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    folder = Path(".videomind") / hashlib.sha256(identity.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def streams(video):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type:format=duration",
        "-of", "json", str(video.resolve())
    ], capture_output=True, timeout=30)
    if result.returncode:
        raise ValueError("ffprobe 无法读取媒体文件")
    return json.loads(result.stdout)


def convert(video, args, output):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video.resolve()),
        *args, str(output)
    ], capture_output=True, timeout=3600)
    return result.returncode == 0 and output.exists() and output.stat().st_size > 0


def check_language(language):
    if language is not None and not re.fullmatch("[a-z]{2,3}", language):
        raise ValueError("请提供原始语音语言代码，例如 en 或 zh")


def subtitles(video, explicit=None, model_name="tiny", refresh=False, *, workspace=None, language=None,
              incremental=False):
    check_language(language)
    sidecar = explicit or video.with_suffix(".srt")
    if explicit or sidecar.is_file():
        return read_srt(sidecar), sidecar
    folder = workspace or cache_dir(video)
    embedded = folder / "embedded.srt"
    speech = folder / f"asr2-{model_name}-{language or 'auto'}.srt"
    if not refresh:
        for cached in (embedded, speech):
            if cached.is_file():
                try:
                    return read_srt(cached), cached
                except ValueError:
                    pass
    info = streams(video)
    tracks = info["streams"]
    with TemporaryDirectory(dir=folder) as tmp:
        output = Path(tmp) / "result.srt"
        for track in tracks:
            if track["codec_type"] != "subtitle":
                continue
            if convert(video, ["-map", f"0:{track['index']}", "-c:s", "srt"], output):
                try:
                    cues = read_srt(output)
                except ValueError:
                    continue
                output.replace(embedded)
                return cues, embedded
        if not any(s["codec_type"] == "audio" for s in tracks):
            raise ValueError("没有可用字幕或音轨，请用 --srt 指定字幕")
        if incremental:
            duration = duration_of(info.get("format", {}).get("duration"))
            if duration:
                parts = Segments(video, folder, duration, model_name, language, refresh)
                return parts, parts.folder
            if incremental == "range":
                raise ValueError("媒体时长未知，无法按时间段转写。请指定字幕或使用 --full-audio。")
            print("媒体时长未知，改用整条音轨转写。", file=sys.stderr)
        audio = Path(tmp) / "audio.wav"
        if not convert(video, ["-map", "0:a:0", "-ac", "1", "-ar", "16000"], audio):
            raise ValueError("FFmpeg 提取音频失败")
        try:
            if language:
                transcribe(audio, output, model_name, language)
            else:
                transcribe(audio, output, model_name)
        except ImportError as exc:
            raise ValueError("缺少转写依赖，请在项目根目录运行 uv sync --locked") from exc
        except (RuntimeError, OSError) as exc:
            raise ValueError(f"本地转写失败，请检查模型下载和可用内存。{exc}") from exc
        cues = read_srt(output)
        output.replace(speech)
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
        ], capture_output=True, timeout=180)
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


def previews(video, times, workers=2, refresh=False):
    folder = cache_dir(video)

    def build(t):
        path = folder / f"frame-{t}.jpg"
        if not refresh and path.exists():
            data = path.read_bytes()
            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                return False
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "preview.jpg"
            staged.write_bytes(extract(video, t))
            staged.replace(path)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(build, sample(times, 12)))
