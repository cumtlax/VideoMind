"""本地字幕提取、语音转写和场景采样。"""
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import wave
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from videomind.media import extract, read_srt, stamp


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


def recognize(model, wav, language=None, *, trace=True, origin=0):
    """分段读取音频。只在多处探测结果一致时锁定语言，避免片头干扰。"""
    import numpy as np

    rate = wav.getframerate()
    frames = wav.getnframes()

    def read(pos, count):
        wav.setpos(pos)
        return np.frombuffer(wav.readframes(count), dtype="<i2").astype("float32") / 32768

    if not language and frames >= rate * 90:
        votes = Counter()
        for frac in (0.1, 0.45, 0.8):
            sample = read(int((frames - 30*rate) * frac), 30*rate)
            lang, confidence, _ = model.detect_language(audio=sample)
            if confidence >= 0.5:
                votes[lang] += 1
        if votes and max(votes.values()) >= 2:
            language = votes.most_common(1)[0][0]
    if trace:
        print(f"语音语言 {language or '逐段自动检测'}", file=sys.stderr)
    step = 90 * rate
    for offset in range(0, frames, step):
        block = read(offset, step)
        def decode(lang, beam):
            segments, _ = model.transcribe(block, language=lang, vad_filter=True,
                                           condition_on_previous_text=False, beam_size=beam,
                                           temperature=0)
            return list(segments)

        rows = decode(language, 3)
        text = " ".join(s.text for s in rows)
        if len(text) > 40 and (any(s.avg_logprob < -1.2 or s.compression_ratio > 2.6 for s in rows)
                               or (language and model.detect_language(audio=block)[0] != language)):
            print(f"{stamp(origin + offset/rate)} 低置信度或语言不一致，重试本段", file=sys.stderr)
            retry = decode(language, 5)
            if retry and sum(s.avg_logprob for s in retry)/len(retry) > sum(s.avg_logprob for s in rows)/len(rows):
                rows = retry
        for segment in rows:
            yield (offset/rate + segment.start,
                   (offset + min(len(block), segment.end*rate))/rate, segment.text)


def speech_model(model_name):
    from faster_whisper import WhisperModel

    print(f"正在本地转写（{model_name}），首次使用需要下载模型…", file=sys.stderr)
    local = Path(".videomind/models") / model_name
    return WhisperModel(str(local) if (local / "model.bin").is_file() else model_name,
                        device="cpu", compute_type="int8")


def transcribe(audio, output, model_name, language=None):
    model = speech_model(model_name)
    # FFmpeg 已统一输出 16 kHz 单声道 PCM，直接传波形，避免二次解码。
    count = 0
    with wave.open(str(audio), "rb") as wav, output.open("w", encoding="utf-8") as f:
        for start, end, raw in recognize(model, wav, language):
            text = " ".join(raw.split())
            if not text or round(end*1000) <= round(start*1000):
                continue
            count += 1
            times = f"{stamp(start)} --> {stamp(end)}".replace(".", ",")
            f.write(f"{count}\n{times}\n{text}\n\n")
    if not count:
        raise ValueError("未识别到语音，请提供外部 SRT")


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
            from videomind.segments import Segments, duration_of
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
