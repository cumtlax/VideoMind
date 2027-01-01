"""在线单视频。外部链接只交给 yt-dlp，模型只能指定时间点。"""
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from videomind.storage import cache
from videomind.video.captions import caption_tracks, choose_track, page_caption
from videomind.video.media import extract, read_srt
from videomind.video.prepare import subtitles
from videomind.video.segments import Segments, duration_of
from videomind.video.transcription import ASR_VERSION


ONLY_BILIBILI = "仅支持 B 站单视频链接或本地视频上传"
BILIBILI_HOSTS = frozenset({"bilibili.com", "www.bilibili.com", "m.bilibili.com"})
SHORT_HOST = "b23.tv"
VIDEO_ID = re.compile(r"(?:BV[A-Za-z0-9]{10}|av[0-9]+)")
PAGE_NUMBER = re.compile(r"[0-9]{1,6}")
SHORT_TOKEN = re.compile(r"[a-zA-Z0-9_-]{1,64}")


class UnsupportedSource(ValueError):
    """历史在线来源不在当前支持的 B 站入口范围内，按不可重试处理。"""


def _bilibili_page(parts):
    """只接受 B 站单视频页面，规范化为 https 地址并保留所选分 P。"""
    if parts.scheme not in ("http", "https"):
        raise ValueError(ONLY_BILIBILI)
    if parts.username is not None or parts.password is not None:
        raise ValueError("视频地址不能包含用户信息")
    default_port = 443 if parts.scheme == "https" else 80
    try:
        port = parts.port
    except ValueError:
        raise ValueError("视频地址端口无效") from None
    if port is not None and port != default_port:
        raise ValueError("B 站视频地址只能使用默认端口")
    if parts.hostname not in BILIBILI_HOSTS:
        raise ValueError(ONLY_BILIBILI)
    path = parts.path.strip("/").split("/")
    if len(path) != 2 or path[0] != "video" or not VIDEO_ID.fullmatch(path[1]):
        raise ValueError("请提供 B 站 /video/ 下的标准单视频地址，例如 https://www.bilibili.com/video/BV1xx411c7mD")
    pages = parse_qs(parts.query, keep_blank_values=True).get("p", ["1"])
    if len(pages) != 1 or not PAGE_NUMBER.fullmatch(pages[0]) or int(pages[0]) < 1:
        raise ValueError("分 P 编号必须是一个正整数，如 ?p=2")
    return f"https://www.bilibili.com/video/{path[1]}?p={int(pages[0])}"


def _short_target(token):
    """短链只访问官方短域一次，不自动跟随跳转，只接受指向 B 站单视频的 Location。"""
    try:
        with httpx.stream("GET", "https://" + SHORT_HOST + "/" + token, timeout=6, follow_redirects=False) as result:
            destination = result.headers.get("location", "") if result.is_redirect else ""
    except httpx.HTTPError:
        raise ValueError("短链接解析失败，请粘贴 B 站视频完整地址") from None
    if not destination:
        raise ValueError("短链接未返回视频地址，请粘贴 B 站视频完整地址")
    target = urlsplit(destination)
    if target.hostname == SHORT_HOST:
        raise ValueError("短链接不能指向另一个短链接，请粘贴 B 站视频完整地址")
    if target.hostname not in BILIBILI_HOSTS:
        raise ValueError("请粘贴 B 站单视频完整地址")
    return _bilibili_page(target)


def canonical_url(url):
    """B 站单视频与 b23.tv 短链唯一入口。其他站点、媒体直链一律拒绝。"""
    if not isinstance(url, str) or not url.strip():
        raise ValueError(ONLY_BILIBILI)
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(ONLY_BILIBILI)
    if parts.username is not None or parts.password is not None:
        raise ValueError("视频地址不能包含用户信息")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("视频地址端口无效") from None
    default_port = 443 if parts.scheme == "https" else 80
    if port is not None and port != default_port:
        raise ValueError("视频地址只能使用默认端口")
    hostname = parts.hostname.lower()
    if hostname == SHORT_HOST:
        token = parts.path.strip("/")
        if not SHORT_TOKEN.fullmatch(token) or parts.query or parts.fragment:
            raise ValueError("无效的 B 站短链接")
        return _short_target(token)
    return _bilibili_page(parts)


def is_bilibili_source(source):
    """不访问网络的本地判断：已保存来源是否为 B 站单视频地址。"""
    if not isinstance(source, str):
        return False
    try:
        return _bilibili_page(urlsplit(source.strip())) is not None
    except ValueError:
        return False


def display_source(source):
    """历史记录渲染用：仅本地规范化已保存地址，不发起短链解析请求。"""
    if not isinstance(source, str):
        return None
    try:
        return _bilibili_page(urlsplit(source.strip()))
    except ValueError:
        return None


def download_error(detail):
    msg = detail.lower()
    if any(word in msg for word in ("sign in", "login", "not a bot", "authentication")):
        return "平台要求登录或验证。请改用有权限访问的本地视频或 SRT 字幕文件。"
    if "fresh cookies" in msg or "cookies are needed" in msg:
        return "平台要求有效的 Cookie。请改用有权限访问的本地视频或 SRT 字幕文件。"
    if re.search(r"\b429\b", msg):
        return ("平台返回限流（HTTP 429），请稍后再试。"
                "若浏览器也出现验证，请先在浏览器完成平台验证；本程序无法保证受限链接可用。")
    if "403" in msg:
        return "平台拒绝访问（403），请检查视频权限和 yt-dlp 版本"
    if "no module named yt_dlp" in msg:
        return "缺少 yt-dlp，请在项目根目录运行 uv sync --locked"
    return "链接解析或媒体获取失败，请检查网络、视频可用性及 yt-dlp 版本"


class OnlineVideo:
    def __init__(self, url, cookies=None, refresh=False):
        self.url = canonical_url(url)
        self.stem = sha256(self.url.encode()).hexdigest()[:24]
        self.folder = cache.folder("sources",self.stem)
        self.cookies = cookies
        self.refresh = refresh
        self.info = None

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
            result = subprocess.run([*command, *args], cwd=work, capture_output=True, check=False,
                                    timeout=timeout, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            raise ValueError("获取在线视频超时，请稍后重试") from None
        if result.returncode:
            raise ValueError(download_error(result.stderr))
        return result

    def requested_page(self):
        pages = parse_qs(urlsplit(self.url).query, keep_blank_values=True).get("p", ["1"])
        return int(pages[0])

    def metadata(self):
        if self.info is None:
            with cache.temporary() as tmp:
                result = self.run(Path(tmp), "--dump-single-json", "--flat-playlist",
                                  "--ignore-no-formats-error", "--", self.url)
            info = json.loads(result.stdout)
            if not isinstance(info, dict) or "entries" in info or info.get("is_live"):
                raise ValueError("仅支持单条非直播视频")
            page = self.requested_page()
            # 所选分集越界时不能回落到 P1：yt-dlp 会返回空格式或缺失分集编号。
            if page > 1 and not str(info.get("id", "")).endswith(f"_p{page}"):
                raise ValueError("所选分集不存在，请核对链接中的 p 参数")
            if not info.get("formats") and not choose_track(info, "auto"):
                if page > 1:
                    raise ValueError("所选分集不存在或不可用，请核对链接中的 p 参数")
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

    def subtitles(self, explicit, language, model, *, incremental=False):
        if explicit:
            return read_srt(explicit), explicit
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", language):
            raise ValueError("字幕语言需要语言代码，如 zh、en 或 auto")
        caption = self.folder / f"captions-{language}.srt"
        speech = self.folder / f"cloud-{ASR_VERSION}-{language}-{model}.srt"
        if not self.refresh:
            cached = [p for p in (caption, speech) if p.is_file()]
            for path in sorted(cached, key=lambda p: p.stat().st_mtime_ns, reverse=True):
                try:
                    cues=read_srt(path)
                    cache.record(self.stem,"字幕",True)
                    return cues,path
                except ValueError:
                    pass
        cache.record(self.stem,"字幕")
        info = self.metadata()
        for key, automatic in caption_tracks(info, language):
            print(f"读取平台字幕 {key}（{'自动' if automatic else '人工'}）", file=sys.stderr)
            # 每次尝试独立目录，避免前一个失败的字幕文件被误读。
            with cache.temporary() as tmp:
                try:
                    path = self.captions(Path(tmp), key, automatic)
                    cues = read_srt(path)
                except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    print(f"字幕不可用。{exc}", file=sys.stderr)
                    continue
                path.replace(caption)
                return cues, caption
        with cache.temporary() as tmp:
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
                duration = duration_of(info.get("duration"))
                if not duration and info.get("direct") and not self.cookies:
                    # 通用直链常没有 duration。仅探测原始 HTTP(S) 媒体，禁止打开本地文件。
                    try:
                        probe = subprocess.run([
                            "ffprobe", "-v", "error", "-protocol_whitelist", "http,https,tcp,tls",
                            "-show_entries", "format=duration", "-of", "csv=p=0", self.url
                        ], capture_output=True, check=False, timeout=15)
                        if not probe.returncode:
                            duration = duration_of(probe.stdout)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
                if duration:
                    parts = Segments(self, self.folder, duration, model,
                                     self.refresh, track=language)
                    return parts, parts.folder
            print("未取得可用字幕，获取音轨并调用百炼转写。无独立音轨时可能下载完整媒体。", file=sys.stderr)
            self.run(work, "-f", "bestaudio/best", "-o", "audio.%(ext)s",
                     "--", self.url, timeout=1800)
            audio = next((p for p in work.glob("audio.*") if p.suffix != ".part"), None)
            if not audio:
                raise ValueError("未获取到音频")
            cues, path = subtitles(audio, model_name=model, refresh=True, workspace=work, asr_folder=self.folder)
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
                                "-of", "csv=p=0", str(path.resolve())], capture_output=True, check=False, timeout=20)
        duration = duration_of(probe.stdout)
        if duration is not None and duration > end - start + 2:
            raise ValueError("平台未按指定范围返回音频")
        return path

    def frames(self, timestamps):
        with cache.lock("frames-"+self.stem, timeout=120):
            return self._frames(timestamps)

    def _frames(self, timestamps):
        found, groups = {}, []
        for t in sorted(set(timestamps)):
            if not 0 <= t < 360000:
                continue
            path = cache.folder("frames",self.stem) / f"frame-{round(t*1000)}.jpg"
            data = None if self.refresh else cache.jpeg(path)
            cache.record(self.stem,"截图",bool(data))
            if data:
                found[t]=data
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

    def _section(self, work, start, end):
        self.run(work, "-f", "bv[height<=720]/b[height<=720]/bv/b",
                 "--download-sections", f"*{start:.3f}-{end:.3f}", "--force-keyframes-at-cuts",
                 "-o", "clip.%(ext)s", "--", self.url, timeout=120)
        clip = next(work.glob("clip.*"), None)
        if not clip:
            raise ValueError("未取得视频片段")
        return clip

    def sample_section(self, start, end, pick):
        """用同一个临时视频段完成预览和高清抽帧，后续视觉识别直接读取帧缓存。"""
        with cache.temporary() as tmp:
            work = Path(tmp)
            clip = self._section(work, start, end)
            # 平台忽略区间参数时不能将片头画面登记在后面的时间点。
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", str(clip),
            ], capture_output=True, timeout=15, check=True)
            length = duration_of(probe.stdout)
            if length is None or not end - start - 1 <= length <= end - start + 2:
                raise ValueError("平台返回的视频片段长度异常")
            times = pick(clip, 0)
            with cache.lock("frames-" + self.stem, timeout=120):
                for t in times:
                    staged = work / "preview.jpg"
                    staged.write_bytes(extract(clip, t - start))
                    staged.replace(cache.folder("frames", self.stem) / f"frame-{round(t*1000)}.jpg")
            return times

    def _clip(self, group):
        if not group:
            return {}
        start = group[0]
        with cache.temporary() as tmp:
            work = Path(tmp)
            clip = self._section(work, start, group[-1] + 2)
            result = {}
            for t in group:
                try:
                    data = extract(clip, t - start)
                except (ValueError, subprocess.TimeoutExpired):
                    continue
                staged = work / "preview.jpg"
                staged.write_bytes(data)
                staged.replace(cache.folder("frames",self.stem) / f"frame-{round(t*1000)}.jpg")
                result[t] = data
            return result
