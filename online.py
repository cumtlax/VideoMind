"""在线单视频。外部链接只交给 yt-dlp，模型只能指定时间点。"""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from media import extract, read_srt
from prepare import subtitles


def canonical_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname or parts.username is not None:
        raise ValueError("需要有效的 HTTP(S) 单视频链接")
    host = parts.hostname.removeprefix("www.")
    path = parts.path.strip("/").split("/")
    query = parse_qs(parts.query)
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


def choose_track(info, language):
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
    return min(choices)[1:] if choices else None


def download_error(detail):
    msg = detail.lower()
    if any(word in msg for word in ("sign in", "login", "not a bot", "authentication")):
        return "平台要求登录或验证。可提供有访问权限的 --cookies 文件，或用 --srt 指定字幕。"
    if "429" in msg:
        return "平台限流（429），请稍后重试"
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

    def subtitles(self, explicit, language, model):
        if explicit:
            return read_srt(explicit), explicit
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", language):
            raise ValueError("--sub-lang 需要语言代码，如 zh、en 或 auto")
        caption = self.folder / f"captions-{language}.srt"
        speech = self.folder / f"speech-{language}-{model}.srt"
        if not self.refresh:
            cached = [p for p in (caption, speech) if p.is_file()]
            for path in sorted(cached, key=lambda p: p.stat().st_mtime_ns, reverse=True):
                try:
                    return read_srt(path), path
                except ValueError:
                    pass
        info = self.metadata()
        track = choose_track(info, language)
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            if track:
                key, automatic = track
                print(f"读取平台字幕 {key}（{'自动' if automatic else '人工'}）", file=sys.stderr)
                try:
                    path = self.captions(work, key, automatic)
                    cues = read_srt(path)
                except ValueError as exc:
                    print(f"字幕不可用。{exc}", file=sys.stderr)
                else:
                    path.replace(caption)
                    return cues, caption
            if not info.get("formats"):
                raise ValueError("没有可用音轨或可读取的字幕，请检查该视频的访问权限")
            print("未取得可用字幕，获取音轨并本地转写原语言。无独立音轨时可能下载完整媒体。", file=sys.stderr)
            self.run(work, "-f", "bestaudio/best", "-o", "audio.%(ext)s",
                     "--", self.url, timeout=1800)
            audio = next((p for p in work.glob("audio.*") if p.suffix != ".part"), None)
            if not audio:
                raise ValueError("未获取到音频")
            cues, path = subtitles(audio, model_name=model, refresh=True, workspace=work)
            path.replace(speech)
            return cues, speech

    def frame(self, t):
        if not math.isfinite(t) or not 0 <= t < 360000:
            raise ValueError("抽帧时间无效")
        path = self.folder / f"frame-{round(t*1000)}.jpg"
        if path.exists() and not self.refresh:
            data = path.read_bytes()
            if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
                return data
        duration = self.metadata().get("duration")
        if duration and t >= duration:
            raise ValueError("抽帧时间超出视频范围")
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            self.run(work, "-f", "bv[height<=720]/b[height<=720]/bv/b",
                     "--download-sections", f"*{t:.3f}-{t+2:.3f}", "--force-keyframes-at-cuts",
                     "-o", "clip.%(ext)s", "--", self.url, timeout=120)
            clip = next(work.glob("clip.*"), None)
            if not clip:
                raise ValueError("未取得视频片段")
            data = extract(clip, 0)
            staged = work / "preview.jpg"
            staged.write_bytes(data)
            staged.replace(path)
            return data
