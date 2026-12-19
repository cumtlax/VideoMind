"""本地字幕与按需抽帧，时间统一使用秒。"""
from dataclasses import dataclass
from pathlib import Path
import math
import re
import subprocess


def stamp(seconds):
    ms = round(seconds * 1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02}.{ms%1000:03}"


def seconds(value):
    h, m, s = value.replace(",", ".").split(":")
    return int(h)*3600 + int(m)*60 + float(s)


@dataclass(frozen=True)
class Cue:
    id: str
    start: float
    end: float
    text: str

    def render(self):
        return f"[{self.id} {stamp(self.start)}–{stamp(self.end)}] {self.text}"


def read_srt(path):
    cues = []
    time = r"(\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3})"
    for block in re.split(r"\n[ \t]*\n+", Path(path).read_text(encoding="utf-8-sig").strip()):
        lines = block.strip().splitlines()
        if lines and lines[0].isdigit():
            lines.pop(0)
        match = re.fullmatch(time + r"\s*-->\s*" + time + r"(?:\s+.*)?", lines[0] if lines else "")
        if not match or len(lines) < 2:
            raise ValueError(f"第 {len(cues)+1} 段字幕格式错误，请使用 UTF-8 SRT")
        start, end = map(seconds, match.groups())
        if end <= start or (cues and start < cues[-1].start):
            raise ValueError(f"字幕时间顺序错误，位置 {stamp(start)}")
        cues.append(Cue(f"S{len(cues)+1:04}", start, end, " ".join(lines[1:])))
    return cues


def terms(text):
    words = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower())
    return {token for w in words for token in (
        [w] if w.isascii() or len(w) == 1 else [w[i:i+2] for i in range(len(w)-1)]
    )}


def search(cues, query):
    keys = terms(query)
    scored = []
    for cue in cues:
        hits = keys & terms(cue.text)
        if hits:
            scored.append((len(hits), cue))
    return [c for _, c in sorted(scored, key=lambda row: -row[0])[:5]]


def interval(cues, start, end):
    if not (0 <= start < end <= start + 120) or not math.isfinite(end):
        raise ValueError("请指定不超过 120 秒的有效时间范围")
    return [c for c in cues if c.start < end and c.end > start][:30]


def extract(video, t):
    if not math.isfinite(t) or not 0 <= t < 360000:
        raise ValueError("抽帧时间无效")
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(t), "-i", str(video.resolve()),
        "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=min(1280\\,iw):-2",
        "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"
    ], capture_output=True, timeout=20)
    if result.returncode or not result.stdout:
        raise ValueError(f"{stamp(t)} 抽帧失败，请检查视频时长和格式")
    return result.stdout
