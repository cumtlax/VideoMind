"""网页字幕发现和平台字幕轨道选择。"""
import re
import subprocess
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen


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
        for url in self.links:
            parts = urlsplit(url)
            base = parts.path.rsplit(".", 1)[0]
            if parts.netloc != host:
                continue
            if base == stem and language == "auto":
                return url
            if base.startswith(stem + ".") and base[len(stem)+1:] == language:
                return url
        return None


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
        proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "webvtt",
                               "-i", "pipe:0", "-f", "srt", str(path)],
                              input=data, capture_output=True, check=False, timeout=30)
        if proc.returncode:
            return None
    return path


def caption_tracks(info, language):
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    original = next((k[:-5] for k in auto if k.endswith("-orig")), None)
    target = language if language != "auto" else original or info.get("language") or ""
    choices = []
    for automatic, tracks in ((False, manual), (True, auto)):
        for key, formats in tracks.items():
            if not formats or key == "live_chat" or not re.fullmatch(r"[\w.-]+", key):
                continue
            base = key.removesuffix("-orig").lower()
            matches = base == target.lower() or (
                (language == "auto" or "-" not in target)
                and base.split("-")[0] == target.lower().split("-")[0])
            if language != "auto" and not matches:
                continue
            rank = (not matches, automatic, base != target.lower(),
                    not key.endswith("-orig"), not base.startswith("zh"), base != "en", key)
            choices.append((rank, key, automatic))
    # 自动模式下只重试首选语言，避免逐条下载几十种机器翻译。
    ranked = sorted(choices)
    if not ranked:
        return []
    primary = ranked[0][1].lower().split("-")[0]
    return [(key, automatic) for _, key, automatic in ranked
            if key.lower().split("-")[0] == primary]


def choose_track(info, language):
    return next(iter(caption_tracks(info, language)), None)
