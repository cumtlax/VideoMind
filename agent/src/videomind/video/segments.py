"""按绝对时间提取音频。缓存原子提交，静音和未处理是两种不同状态。"""
import json
import math
import subprocess
import sys
import wave
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from videomind.video.media import Cue, stamp
from videomind.video.transcription import recognize, speech_model

STEP = 90


def duration_of(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return round(seconds, 3) if 0.001 <= seconds < 360000 else None


def atomic_write(path, text):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(text, encoding="utf-8", newline="\n")
        staged.replace(path)


class Segments:
    def __init__(self, video, folder, duration, model_name, language=None, refresh=False, *, track=None):
        self.video = video
        self.duration = duration
        self.count = math.ceil(duration / STEP)
        self.model_name = model_name
        self.language = language
        self.model = None
        self.remote = track is not None
        identity = json.dumps(["speech-v14", duration, STEP, model_name, language, track])
        root = folder / ("segments-" + sha256(identity.encode()).hexdigest()[:24])
        root.mkdir(parents=True, exist_ok=True)
        # 手动刷新开启新一代分段，未完成的区间不能混入旧结果。
        marker = root / "generation"
        generation = marker.read_text(encoding="ascii", errors="replace") if marker.exists() else "0"
        if refresh or not generation or len(generation) > 32 or any(c not in "0123456789abcdef" for c in generation):
            generation = uuid4().hex
            atomic_write(marker, generation)
        self.folder = root / generation
        self.folder.mkdir(exist_ok=True)
        self.identity = sha256(str(self.folder.resolve()).encode()).hexdigest()

    def bounds(self, number):
        if not 0 <= number < self.count:
            raise ValueError("无效的分段编号")
        return number * STEP, min(self.duration, (number+1) * STEP)

    def export(self, cues):
        """完整覆盖后生成标准 SRT，供离线检索及评测使用。"""
        path = self.folder / "complete.srt"
        text = ""
        if cues:
            text = "".join(
                f"{i}\n{stamp(c.start).replace('.', ',')} --> {stamp(c.end).replace('.', ',')}\n{c.text}\n\n"
                for i, c in enumerate(cues, 1))
        if text and (not path.exists() or path.read_bytes() != text.encode("utf-8")):
            atomic_write(path, text)
        return path

    def intersect(self, start, end):
        if not 0 <= start < end or not math.isfinite(end) or start >= self.duration:
            raise ValueError(f"时间范围无效，媒体时长 {stamp(self.duration)}")
        return range(int(start // STEP), math.ceil(min(end, self.duration) / STEP))

    def cached(self, number):
        path = self.folder / f"{number}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            start, end = self.bounds(number)
            if data["range"] != [start, end] or not isinstance(data["cues"], list):
                return None
            rows = tuple(Cue(**row) for row in data["cues"])
            last = start
            for n, row in enumerate(rows, 1):
                if (row.id != self.cue_id(number, n) or not last <= row.start < row.end <= end
                        or not isinstance(row.text, str) or not row.text.strip()):
                    return None
                last = row.start
            return rows
        except (ValueError, TypeError, KeyError, OSError):
            return None

    @staticmethod
    def cue_id(number, ordinal):
        # 固定编号空间保证乱序解析不会改变已经引用的 ID。
        return f"S{number * 100000 + ordinal:04}"

    def transcribe(self, number, trace=False):
        start, end = self.bounds(number)
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            source = self.video.audio_section(work, start, end) if self.remote else self.video
            audio = work / "part.wav"
            args = ["ffmpeg", "-nostdin", "-v", "error"]
            if not self.remote:
                args += ["-ss", str(start)]
            args += ["-i", str(source.resolve()), "-map", "0:a:0", "-t", str(end-start),
                     "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio)]
            result = subprocess.run(args, capture_output=True, timeout=90)
            if result.returncode or not audio.is_file():
                raise ValueError("FFmpeg 无法提取该段音频")
            rows = []
            with wave.open(str(audio), "rb") as wav:
                length = wav.getnframes() / wav.getframerate()
                if self.remote and (not length or length + 1 < end-start):
                    raise ValueError("平台返回的音频片段不完整")
                if length:
                    if self.model is None:
                        self.model = speech_model(self.model_name)
                    for a, b, text in recognize(self.model, wav, self.language, trace=trace, origin=start):
                        a, b = max(start, round(start+a, 3)), min(end, round(start+b, 3))
                        text = " ".join(text.split())
                        if text and a < b:
                            rows.append((a, b, text))
            cues = tuple(Cue(self.cue_id(number, i), *row) for i, row in enumerate(sorted(rows), 1))
            data = {"range": [start, end], "cues": [asdict(c) for c in cues]}
            atomic_write(self.folder / f"{number}.json", json.dumps(data, ensure_ascii=False))
        if trace:
            print(f"分段 {number+1}/{self.count} · {stamp(start)}–{stamp(end)} · {len(cues)} 条", file=sys.stderr)
        return cues
