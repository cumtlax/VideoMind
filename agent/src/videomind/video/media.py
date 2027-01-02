"""本地字幕与按需抽帧，时间统一使用秒。"""
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


def stamp(seconds):
    ms = round(seconds * 1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02}.{ms%1000:03}"


def replay_mark(start, end):
    """短句从句首回看；长段只给出证据覆盖区间，不推测句内位置。"""
    if end - start <= 5:
        return stamp(start).split(".")[0]
    return stamp(start).split(".")[0] + "–" + stamp(end).split(".")[0]


def seconds(value):
    h, m, s = value.replace(",", ".").split(":")
    return int(h)*3600 + int(m)*60 + float(s)


def duration_of(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return round(seconds, 3) if 0.001 <= seconds < 360000 else None


class Cues(list):
    """字幕或转写结果。asr 标记这批内容是否来自语音转写。"""

    def __init__(self, items=(), *, asr=False, gaps=()):
        super().__init__(items)
        self.asr = asr
        self.gaps = gaps


@dataclass(frozen=True)
class Cue:
    id: str
    start: float
    end: float
    text: str

    def render(self):
        return f"[{self.id} {stamp(self.start)}–{stamp(self.end)}] {self.text}"


class InvalidMedia(ValueError):
    """不可通过重复提交同一份输入解决的媒体错误。"""


def read_srt(path):
    content = Path(path).read_text(encoding="utf-8-sig").strip()
    if not content:
        return []
    cues = []
    time = r"(\d{2,}:[0-5]\d:[0-5]\d[,.]\d{3})"
    for block in re.split(r"\n[ \t]*\n+", content):
        lines = block.strip().splitlines()
        if lines and lines[0].isdigit():
            lines.pop(0)
        match = re.fullmatch(time + r"\s*-->\s*" + time + r"(?:\s+.*)?", lines[0] if lines else "")
        if not match or len(lines) < 2:
            raise InvalidMedia(f"第 {len(cues)+1} 段字幕格式错误，请使用 UTF-8 SRT")
        start, end = map(seconds, match.groups())
        if end <= start or (cues and start < cues[-1].start):
            raise InvalidMedia(f"字幕时间顺序错误，位置 {stamp(start)}")
        cues.append(Cue(f"S{len(cues)+1:04}", start, end, " ".join(lines[1:])))
    return cues


def extract(video, t):
    if not math.isfinite(t) or not 0 <= t < 360000:
        raise ValueError("抽帧时间无效")
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-ss", str(t), "-i", str(video.resolve()),
        "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=min(1280\\,iw):-2",
        "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"
    ], capture_output=True, check=False, timeout=20)
    if result.returncode or not result.stdout:
        raise ValueError(f"{stamp(t)} 抽帧失败，请检查视频时长和格式")
    return result.stdout


def language_tag(label):
    """统一平台、字幕文件名及 FFmpeg 的中英文标签。空值为未标注。"""
    code = (label or "").strip().lower().replace("_", "-").removeprefix("ai-").removesuffix("-orig")
    if code in ("", "und", "unknown"):
        return ""
    if code in ("简体", "简体中文", "中文", "chs", "sc", "chinese"):
        return "zh-hans"
    if code in ("英文", "英语", "english"):
        return "en"
    base, *tags = code.split("-")
    if base in ("en", "eng"):
        return "en"
    if base in ("zh", "zho", "chi", "cmn"):
        if not tags:
            return "zh"
        if "hans" in tags or set(tags) <= {"cn", "sg", "chs", "sc"}:
            return "zh-hans"
    return None


def track_rank(label, original=""):
    tag = language_tag(label)
    if tag is None:
        return None
    preferred = language_tag(original)
    match = bool(tag and preferred and tag.split("-")[0] == preferred.split("-")[0])
    return (not match, ("zh-hans", "zh", "en", "").index(tag))


def caption_tracks(info, language):
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    original = next((k for k in auto if k.endswith("-orig") and language_tag(k)), info.get("language"))
    target = original if language == "auto" else language
    choices = []
    for automatic, tracks in ((False, manual), (True, auto)):
        for key, formats in tracks.items():
            if not formats or not re.fullmatch(r"[\w.-]+", key):
                continue
            rank = track_rank(key, target)
            if rank is None or not language_tag(key):
                continue
            if language != "auto" and (
                rank[0] or ("-" in language and language_tag(key) != language_tag(language))
            ):
                continue
            choices.append((rank, automatic, not key.endswith("-orig"), key))
    # 每个启用的语言仅保留一条人工轨和一条自动轨，避免大量翻译轨重试。
    result = []
    tried = set()
    for _, automatic, _, key in sorted(choices):
        group = (language_tag(key).split("-")[0], automatic)
        if group not in tried:
            result.append((key, automatic))
            tried.add(group)
    return result


def choose_track(info, language):
    return next(iter(caption_tracks(info, language)), None)
