"""在线单视频。外部链接只交给 yt-dlp，模型只能指定时间点。"""
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

from videomind.media import extract, read_srt
from videomind.prepare import check_language, subtitles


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
                              input=data, capture_output=True, timeout=30)
        if proc.returncode:
            return None
    return path


def canonical_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username is not None:
        raise ValueError("需要有效的 HTTP(S) 单视频链接")
    host = parts.hostname.removeprefix("www.")
    path = parts.path.strip("/").split("/")
    query = parse_qs(parts.query)
    if host == "douyin.com":
        key = path[1] if len(path) == 2 and path[0] == "video" else query.get("modal_id", [""])[0]
        if re.fullmatch(r"\d+", key):
            return f"https://www.douyin.com/video/{key}"
        raise ValueError("请提供抖音单条视频链接，或包含 modal_id 的视频页面")
    if host in ("youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be",
                "youtube-nocookie.com"):
        if host == "youtu.be":
            key = path[0]
        elif path[0] in ("shorts", "embed", "live") and len(path) > 1:
            key = path[1]
        else:
            key = query.get("v", [""])[0]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", key):
            raise ValueError("请提供 YouTube 单条视频链接，暂不处理频道或播放列表")
        return "https://www.youtube.com/watch?v=" + key
    if host in ("bilibili.com", "m.bilibili.com") and len(path) >= 2 and path[0] == "video":
        page = query.get("p", ["1"])[0]
        if re.fullmatch(r"(?:BV\w+|av\d+)", path[1]) and page.isdigit():
            return f"https://www.bilibili.com/video/{path[1]}?p={int(page)}"
    return url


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


def download_error(detail):
    msg = detail.lower()
    if any(word in msg for word in ("sign in", "login", "not a bot", "authentication")):
        return "平台要求登录或验证。可提供有访问权限的 --cookies 文件，或用 --srt 指定字幕。"
    if "fresh cookies" in msg or "cookies are needed" in msg:
        return "平台要求有效的 Cookie。请先在浏览器正常打开视频，再用 --cookies 指定本地 Cookie 文件。"
    if re.search(r"\b429\b", msg):
        return ("平台返回限流（HTTP 429），请稍后再试。"
                "若浏览器也出现验证，请先在浏览器完成平台验证；本程序无法保证受限链接可用。")
    if "403" in msg:
        return "平台拒绝访问（403），请检查视频权限和 yt-dlp 版本"
    if "no module named yt_dlp" in msg:
        return "缺少 yt-dlp，请在当前环境运行 python -m pip install -r requirements.txt"
    return "链接解析或媒体获取失败，请检查网络、视频可用性及 yt-dlp 版本"


class OnlineVideo:
    def __init__(self, url, cookies=None, refresh=False):
        self.url = canonical_url(url)
        self.stem = sha256(self.url.encode()).hexdigest()[:24]
        self.folder = Path(".videomind/sources") / self.stem
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cookies = cookies
        self.refresh = refresh
        self.info = None

    def link(self, t):
        if self.url.startswith(("https://www.youtube.com/watch?v=", "https://www.bilibili.com/video/")):
            return f"{self.url}&t={int(t)}"
        return ""

    def run(self, work, *args, timeout=90):
        command = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                   "--playlist-end", "1", "--no-progress", "--socket-timeout", "15",
                   "--retries", "1", "--extractor-retries", "1", "--encoding", "utf-8"]
        if shutil.which("node"):
            command.extend(["--js-runtimes", "node"])
        if self.cookies:
            shutil.copyfile(self.cookies, work / "auth.txt")
            command.extend(["--cookies", "auth.txt"])
        try:
            result = subprocess.run([*command, *args], cwd=work, capture_output=True,
                                    timeout=timeout, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise ValueError("获取在线视频超时，请稍后重试") from None
        if result.returncode:
            raise ValueError(download_error(result.stderr))
        return result

    def metadata(self):
        if self.info is None:
            with TemporaryDirectory(dir=self.folder) as tmp:
                result = self.run(Path(tmp), "--dump-single-json", "--flat-playlist",
                                  "--ignore-no-formats-error", "--", self.url)
            info = json.loads(result.stdout)
            if not isinstance(info, dict) or "entries" in info or info.get("is_live"):
                raise ValueError("仅支持单条非直播视频")
            if not info.get("formats") and not choose_track(info, "auto"):
                raise ValueError(download_error(result.stderr))
            self.info = info
        return self.info

    def captions(self, work, key, automatic):
        # 只在临时目录保存可能包含签名地址的元信息。
        (work / "source.json").write_text(json.dumps(self.info), encoding="utf-8")
        self.run(work, "--load-info-json", "source.json", "--skip-download", "--ignore-no-formats-error",
                 "--write-auto-subs" if automatic else "--write-subs",
                 "--sub-langs", "^" + re.escape(key) + "$", "--sub-format", "srt/vtt/best",
                 "--convert-subs", "srt", "-o", "track.%(ext)s")
        path = next(work.glob("track.*.srt"), None)
        if not path:
            raise ValueError("平台字幕无法转换为 SRT")
        return path

    def subtitles(self, explicit, language, model, asr_language=None, *, incremental=False):
        check_language(asr_language)
        if explicit:
            return read_srt(explicit), explicit
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", language):
            raise ValueError("--sub-lang 需要语言代码，如 zh、en 或 auto")
        caption = self.folder / f"captions-{language}.srt"
        speech = self.folder / f"speech2-{language}-{model}-{asr_language or 'auto'}.srt"
        if not self.refresh:
            cached = [p for p in (caption, speech) if p.is_file()]
            for path in sorted(cached, key=lambda p: p.stat().st_mtime_ns, reverse=True):
                try:
                    return read_srt(path), path
                except ValueError:
                    pass
        info = self.metadata()
        for key, automatic in caption_tracks(info, language):
            print(f"读取平台字幕 {key}（{'自动' if automatic else '人工'}）", file=sys.stderr)
            # 每次尝试独立目录，避免前一个失败的字幕文件被误读。
            with TemporaryDirectory(dir=self.folder) as tmp:
                try:
                    path = self.captions(Path(tmp), key, automatic)
                    cues = read_srt(path)
                except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    print(f"字幕不可用。{exc}", file=sys.stderr)
                    continue
                path.replace(caption)
                return cues, caption
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            if info.get("extractor", "").lower() in ("generic", "html5") and not info.get("direct"):
                try:
                    path = page_caption(self.url, language, work)
                    if path:
                        cues = read_srt(path)
                        path.replace(caption)
                        print("已获取网页独立字幕，跳过音视频下载", file=sys.stderr)
                        return cues, caption
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    print("网页独立字幕不可用，继续检查音轨", file=sys.stderr)
            if not info.get("formats"):
                raise ValueError("没有可用音轨或可读取的字幕，请检查该视频的访问权限")
            if incremental:
                from videomind.segments import Segments, duration_of
                duration = duration_of(info.get("duration"))
                if not duration and info.get("direct") and not self.cookies:
                    # 通用直链常没有 duration。仅探测原始 HTTP(S) 媒体，禁止打开本地文件。
                    try:
                        probe = subprocess.run([
                            "ffprobe", "-v", "error", "-protocol_whitelist", "http,https,tcp,tls",
                            "-show_entries", "format=duration", "-of", "csv=p=0", self.url
                        ], capture_output=True, timeout=15)
                        if not probe.returncode:
                            duration = duration_of(probe.stdout)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if duration:
                    parts = Segments(self, self.folder, duration, model, asr_language,
                                     self.refresh, track=language)
                    return parts, parts.folder
                if incremental == "range":
                    raise ValueError("平台未提供时长，无法按需取音轨。请指定字幕或使用 --full-audio。")
            print("未取得可用字幕，获取音轨并本地转写原语言。无独立音轨时可能下载完整媒体。", file=sys.stderr)
            self.run(work, "-f", "bestaudio/best", "-o", "audio.%(ext)s",
                     "--", self.url, timeout=1800)
            audio = next((p for p in work.glob("audio.*") if p.suffix != ".part"), None)
            if not audio:
                raise ValueError("未获取到音频")
            cues, path = subtitles(audio, model_name=model, refresh=True, workspace=work,
                                   language=asr_language)
            path.replace(speech)
            return cues, speech

    def audio_section(self, work, start, end):
        """按原片绝对时间请求音频，不在失败时悄悄改为下载整片。"""
        self.run(work, "-f", "bestaudio/best", "--download-sections",
                 f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts",
                 "-o", "section.%(ext)s", "--", self.url, timeout=180)
        path = next((p for p in work.glob("section.*") if p.suffix != ".part"), None)
        if not path:
            raise ValueError("未获取到音频片段")
        # 部分站点忽略区间参数，此时不可将片头内容错误标注为请求时间。
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                "-of", "csv=p=0", str(path.resolve())], capture_output=True, timeout=20)
        from videomind.segments import duration_of
        duration = duration_of(probe.stdout)
        if duration is not None and duration > end - start + 2:
            raise ValueError("平台未按指定范围返回音频")
        return path

    def frame(self, t):
        if not math.isfinite(t) or not 0 <= t < 360000:
            raise ValueError("抽帧时间无效")
        data = self.frames([t]).get(t)
        if not data:
            raise ValueError("未取得指定位置的画面")
        return data

    def frames(self, timestamps):
        found, groups = {}, []
        for t in sorted(set(timestamps)):
            if not 0 <= t < 360000:
                continue
            path = self.folder / f"frame-{round(t*1000)}.jpg"
            if path.exists() and not self.refresh:
                data = path.read_bytes()
                if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                    found[t] = data
                    continue
            if not groups or t - groups[-1][-1] > 4 or t - groups[-1][0] > 10:
                groups.append([])
            groups[-1].append(t)
        if not groups:
            return found
        duration = self.metadata().get("duration")
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(self._clip, [t for t in group if not duration or t < duration])
                    for group in groups]
            for job in jobs:
                try:
                    found.update(job.result())
                except (ValueError, OSError, subprocess.TimeoutExpired):
                    if len(jobs) == 1:
                        raise
        return found

    def _clip(self, group):
        if not group:
            return {}
        start = group[0]
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            self.run(work, "-f", "bv[height<=720]/b[height<=720]/bv/b",
                     "--download-sections", f"*{start:.3f}-{group[-1]+2:.3f}", "--force-keyframes-at-cuts",
                     "-o", "clip.%(ext)s", "--", self.url, timeout=120)
            clip = next(work.glob("clip.*"), None)
            if not clip:
                raise ValueError("未取得视频片段")
            result = {}
            for t in group:
                try:
                    data = extract(clip, t - start)
                except (ValueError, subprocess.TimeoutExpired):
                    continue
                staged = work / "preview.jpg"
                staged.write_bytes(data)
                staged.replace(self.folder / f"frame-{round(t*1000)}.jpg")
                result[t] = data
            return result
