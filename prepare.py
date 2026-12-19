"""本地字幕提取、语音转写和场景采样。"""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import wave
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from media import extract, read_srt, stamp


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


def transcribe(audio, output, model_name):
    from faster_whisper import WhisperModel
    import numpy as np

    print(f"正在本地转写（{model_name}），首次使用需要下载模型…", file=sys.stderr)
    local = Path(".videomind/models") / model_name
    model = WhisperModel(str(local) if (local / "model.bin").is_file() else model_name,
                         device="cpu", compute_type="int8")
    # FFmpeg 已统一输出 16 kHz 单声道 PCM，直接传波形，避免二次解码。
    with wave.open(str(audio), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32")
    samples /= 32768
    segments, _ = model.transcribe(samples, vad_filter=True, beam_size=3)
    count = 0
    with output.open("w", encoding="utf-8") as f:
        for segment in segments:
            text = " ".join(segment.text.split())
            if not text or round(segment.end*1000) <= round(segment.start*1000):
                continue
            count += 1
            times = f"{stamp(segment.start)} --> {stamp(segment.end)}".replace(".", ",")
            f.write(f"{count}\n{times}\n{text}\n\n")
    if not count:
        raise ValueError("未识别到语音，请提供外部 SRT")


def subtitles(video, explicit=None, model_name="tiny", refresh=False, *, workspace=None):
    sidecar = explicit or video.with_suffix(".srt")
    if explicit or sidecar.is_file():
        return read_srt(sidecar), sidecar
    folder = workspace or cache_dir(video)
    embedded = folder / "embedded.srt"
    speech = folder / f"asr-{model_name}.srt"
    if not refresh:
        for cached in (embedded, speech):
            if cached.is_file():
                try:
                    return read_srt(cached), cached
                except ValueError:
                    pass
    tracks = streams(video)["streams"]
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
        audio = Path(tmp) / "audio.wav"
        if not convert(video, ["-map", "0:a:0", "-ac", "1", "-ar", "16000"], audio):
            raise ValueError("FFmpeg 提取音频失败")
        try:
            transcribe(audio, output, model_name)
        except ImportError as exc:
            raise ValueError("请使用安装了 requirements.txt 的 Python 环境运行转写") from exc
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


def scene_times(video, refresh=False):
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
    duration = float(streams(video)["format"].get("duration", "0"))
    if not 0 < duration < 360000:
        raise ValueError("无法确定有效视频时长")
    times = scan(video, duration)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "scenes.json"
        staged.write_text(json.dumps(times), encoding="utf-8")
        staged.replace(path)
    return times


def sample(times, limit):
    if len(times) <= limit:
        return times
    if limit == 1:
        return [times[len(times)//2]]
    return [times[round(i*(len(times)-1)/(limit-1))] for i in range(limit)]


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
