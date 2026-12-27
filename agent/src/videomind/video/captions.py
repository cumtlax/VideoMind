"""网页字幕发现和平台字幕轨道选择。"""

import re
import subprocess
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen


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


class CaptionLinks(HTMLParser):
    """仅选择和页面中视频文件同源、同名的独立字幕，避免串到其他讲座。"""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.videos = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag not in ("video", "source", "a"):
            return
        url = urljoin(self.page, dict(attrs).get("href" if tag == "a" else "src") or "")
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or parts.username:
            return
        path = parts.path
        if tag == "a" and path.lower().endswith((".srt", ".vtt")):
            self.links.append(url)
        elif tag != "a" and path.lower().endswith((".webm", ".mp4", ".m4v", ".mov")):
            self.videos.add((parts.netloc, path.rsplit(".", 1)[0].removesuffix(".av1")))

    def match(self, language):
        if len(self.videos) != 1:
            return None
        host, stem = next(iter(self.videos))
        candidates = []
        for url in self.links:
            parts = urlsplit(url)
            base = parts.path.rsplit(".", 1)[0]
            if parts.netloc != host or (base != stem and not base.startswith(stem + ".")):
                continue
            label = base[len(stem) + 1 :]
            if language != "auto" and label != language:
                continue
            rank = track_rank(label)
            if rank is not None:
                candidates.append((rank, url))
        return min(candidates)[1] if candidates else None


def page_caption(page, language, work):
    with urlopen(page, timeout=12) as response:
        if response.headers.get_content_type() != "text/html":
            return None
        parser = CaptionLinks(response.geturl())
        parser.feed(response.read(2_000_000).decode("utf-8", errors="replace"))
    link = parser.match(language)
    if not link:
        return None
    with urlopen(link, timeout=20) as response:
        data = response.read(10_000_001)
    if len(data) > 10_000_000:
        return None
    path = work / "linked.srt"
    if urlsplit(link).path.lower().endswith(".srt"):
        path.write_bytes(data)
    else:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "webvtt", "-i", "pipe:0", "-f", "srt", str(path)],
            input=data,
            capture_output=True,
            check=False,
            timeout=30,
        )
        if proc.returncode:
            return None
    return path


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
