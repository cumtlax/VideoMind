"""磁盘缓存。跨进程短锁保护计数，独立资源锁保护处理和清理。"""

import json
import logging
import re
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock, Timeout

from videomind.config import setting

ROOT = Path(".videomind")
KINDS = ("videos", "sources", "frames", "temp")
KEY = re.compile("[a-f0-9]{24}")
LOG = logging.getLogger(__name__)


def digest(text):
    return sha256(text.encode()).hexdigest()[:24]


def local_key(video):
    path = Path(video).resolve()
    stat = path.stat()
    return digest(f"2:{path}:{stat.st_size}:{stat.st_mtime_ns}")


def safe(path):
    # 不跟随符号链接或 Windows 目录联接。
    return not (path.is_symlink() or path.is_junction())


def layout():
    for path in (ROOT, *(ROOT / name for name in (*KINDS, "models", ".locks"))):
        if not safe(path):
            raise ValueError("缓存目录不能使用链接或目录联接")
        path.mkdir(exist_ok=True)


def lock(name, timeout=5):
    layout()
    path = ROOT / ".locks" / (name + ".lock")
    if not safe(path):
        raise ValueError("无效缓存锁路径")
    return FileLock(path, timeout=timeout)


def folder(kind, key):
    if kind not in KINDS or not KEY.fullmatch(key):
        raise ValueError("无效缓存标识")
    layout()
    path = ROOT / kind / key
    if not safe(path):
        raise ValueError("缓存目录不能使用链接")
    path.mkdir(exist_ok=True)
    return path


@contextmanager
def temporary():
    key = uuid4().hex[:24]
    with lock("temp-" + key):
        path = folder("temp", key)
        try:
            with TemporaryDirectory(dir=path) as tmp:
                yield tmp
        finally:
            if not any(path.iterdir()):
                path.rmdir()


def usage():
    path = ROOT / "usage.json"
    if not safe(path):
        raise ValueError("无效缓存记录路径")
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(not isinstance(v, dict) for v in data.values()):
        raise ValueError("缓存统计格式错误")
    for entry in data.values():
        counts = entry.get("counts", {})
        if not isinstance(entry.get("last", 0), (int, float)) or not isinstance(counts, dict):
            raise ValueError("缓存统计记录损坏")  # noqa: TRY004 - 配置文件内容无效
        for pair in counts.values():
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(n) is int and n >= 0 for n in pair)
                or not sum(pair)
            ):
                raise ValueError("缓存命中次数无效")
    return data


def record(key, category=None, hit=False, *, video_id=None):
    if not KEY.fullmatch(key):
        return
    try:
        with lock("usage"):
            data = usage()
            entry = data.setdefault(key, {})
            entry["last"] = time.time()
            if video_id:
                entry["video_id"] = str(video_id)
            if category:
                counts = entry.setdefault("counts", {}).setdefault(category, [0, 0])
                counts[0 if hit else 1] += 1
            staged = ROOT / "usage.tmp"
            if not safe(staged):
                raise ValueError("无效统计文件")
            staged.write_text(json.dumps(data), encoding="utf-8")
            staged.replace(ROOT / "usage.json")
    except (ValueError, OSError, Timeout):
        LOG.warning("缓存统计写入失败，继续处理")


def summary_draft(video_id, signature, raw=None):
    """只保存候选 JSON，读取后须重新绑定本次字幕并复核，不能直接返回缓存答案。"""
    if video_id is None:
        return None
    key = digest(str(video_id))
    try:
        with lock("videos-" + key):
            path = folder("videos", key) / f"summary-{digest(signature)}.json"
            if not safe(path):
                return None
            if raw == "":
                path.unlink(missing_ok=True)
            elif raw is None:
                if path.is_file() and path.stat().st_size <= 256_000:
                    return path.read_text(encoding="utf8")
            else:
                with TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    staged.write_text(raw, encoding="utf8")
                    staged.replace(path)
    except (OSError, Timeout, ValueError):
        LOG.warning("摘要缓存不可用，继续处理")
    return None


def jpeg(path):
    if path.is_file() and safe(path):
        data = path.read_bytes()
        if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
            return data
    return None


def local_frame(path, t, extract):
    key = local_key(path)
    with lock("frames-" + key):
        target = folder("frames", key) / f"frame-{round(t * 1000)}.jpg"
        data = jpeg(target)
        record(key, "截图", bool(data))
        if data is None:
            data = extract(path, t)
            with temporary() as tmp:
                staged = Path(tmp) / "frame.jpg"
                staged.write_bytes(data)
                staged.replace(target)
        return data


def migrate():
    """只移动已识别的旧目录和帧，不覆盖已有文件。"""
    layout()
    moved = 0
    with lock("migration"):
        root = ROOT.resolve(strict=True)
        for old in list(root.iterdir()):
            if KEY.fullmatch(old.name) and safe(old) and old.is_dir():
                target = root / "videos" / old.name
                if old.resolve().parent != root or target.resolve().parent != root / "videos":
                    raise ValueError("无效迁移目录")
                if not target.exists() and safe(target):
                    old.rename(target)
                    moved += 1
                else:
                    LOG.warning("新旧目录并存，保留旧目录 %s", old.name)
        for source in (ROOT / "sources").iterdir():
            if not (KEY.fullmatch(source.name) and safe(source) and source.is_dir()):
                continue
            for photo in source.glob("frame-*.jpg"):
                if safe(photo) and photo.is_file() and re.fullmatch(r"frame-\d+\.jpg", photo.name):
                    target = folder("frames", source.name) / photo.name
                    if safe(target) and not target.exists():
                        photo.rename(target)
                        moved += 1
    return moved


def managed(kind, relative):
    if kind == "temp":
        return bool(re.fullmatch(r"tmp[\w-]+/[^/]+", relative))
    if kind == "frames":
        return bool(re.fullmatch(r"frame-\d+\.jpg|vision-[a-f0-9]{64}\.json", relative))
    return bool(
        re.fullmatch(
            r"asr-[a-f0-9]{64}\.json|summary-[a-f0-9]{24}\.json|embedded\.srt|captions-[\w-]+\.srt|cloud-v[123]-[\w-]+\.srt|scenes\.json|frame-[\d.]+\.jpg"
            r"|segments-[a-f0-9]{24}/(?:generation|[a-f0-9]{1,32}/(?:\d+\.json|block-\d+-\d+(?:-\d+)?\.json|complete\.srt))",
            relative,
        )
    )


def _remove_file(path):
    path.unlink(missing_ok=True)
    if re.fullmatch(r"asr-[a-f0-9]{64}\.json", path.name):
        key = path.stem[4:]
        index = ROOT / "asr-index"
        shard = index / key[:2]
        bucket = shard / key
        if safe(index) and safe(shard) and safe(bucket):
            marker = bucket / f"{path.parent.parent.name}-{path.parent.name}"
            marker.unlink(missing_ok=True)
            try:
                bucket.rmdir()
            except OSError:
                pass  # 其他来源仍在复用


def inventory(path):
    files = []
    dirs = []

    def visit(directory):
        for item in directory.iterdir():
            if not safe(item):
                raise ValueError("存在链接")
            if item.is_dir():
                visit(item)
                dirs.append(item)
            elif item.is_file() and managed(path.parent.name, item.relative_to(path).as_posix()):
                files.append(item)
            else:
                raise ValueError("存在非缓存文件")

    visit(path)
    return files, dirs


def keys_for(video_id, source, kind):
    keys = {k for k, v in usage().items() if v.get("video_id") == str(video_id)}
    if kind == "ONLINE":
        keys.add(digest(source))
    elif Path(source).is_file():
        keys.add(local_key(Path(source)))
    return keys


def report(keys=None, *, clean=False, expired=False, apply=False, days=None, protected=()):
    layout()
    days = setting("CACHE_TTL_DAYS", 30, 1) if days is None else days
    if apply and (not clean or (keys is None and not expired)):
        raise ValueError("必须指定视频或仅清理过期缓存")
    if days < 1:
        raise ValueError("过期天数至少为 1")
    cutoff = time.time() - days * 86400
    stats = usage()
    counts = {}
    for key, entry in stats.items():
        if keys is None or key in keys:
            for name, pair in entry.get("counts", {}).items():
                total = counts.setdefault(name, [0, 0])
                total[0] += pair[0]
                total[1] += pair[1]
    size = number = skipped = 0
    details = []
    for kind in KINDS:
        for path in sorted((ROOT / kind).iterdir()):
            key = path.name
            if not KEY.fullmatch(key) or (keys is not None and (kind == "temp" or key not in keys)):
                continue
            if key in protected or not safe(path) or not path.is_dir():
                skipped += 1
                continue
            try:
                with lock(kind + "-" + key, 0):
                    files, dirs = inventory(path)
                    if expired:
                        last = max(
                            [
                                path.stat().st_mtime,
                                usage().get(key, {}).get("last", 0),
                                *(item.stat().st_mtime for item in files),
                            ]
                        )
                        if last >= cutoff:
                            continue
                    length = sum(f.stat().st_size for f in files)
                    if clean:
                        details.append(f"{kind}/{key}  {length:,} B")
                        if apply:
                            for item in files:
                                _remove_file(item)
                            for directory in dirs:
                                directory.rmdir()
                            path.rmdir()
                    size += length
                    number += len(files)
            except (ValueError, OSError, Timeout):
                skipped += 1
    action = ("已清理" if apply else "预览，可清理") if clean else "磁盘缓存"
    lines = [f"{action} {number} 个文件，{size:,} B，跳过 {skipped} 个占用或异常目录", *details]
    if not clean:
        for name, (hits, misses) in sorted(counts.items()):
            lines.append(f"{name}  命中 {hits} 次，未命中 {misses} 次，复用率 {hits / (hits + misses):.1%}")
        if not counts:
            lines.append("暂无复用记录。")
    return "\n".join(lines)

def purge_keys(keys):
    """仅清理指定缓存。目录正在被使用时抛出 Timeout，交由清理任务稍后重试。"""
    for key in keys:
        if not KEY.fullmatch(key):
            raise ValueError("无效缓存标识")
        for kind in ("videos", "sources", "frames"):
            with lock(f"{kind}-{key}", 0):
                path = ROOT / kind / key
                if not safe(path):
                    raise ValueError("缓存目录含链接")
                if not path.exists():
                    continue
                files, dirs = inventory(path)
                for file in files:
                    _remove_file(file)
                for directory in dirs:
                    directory.rmdir()
                path.rmdir()
    with lock("usage"):
        data = usage()
        if any(key in data for key in keys):
            for key in keys:
                data.pop(key, None)
            staged = ROOT / "usage.tmp"
            if not safe(staged):
                raise ValueError("无效统计文件")
            staged.write_text(json.dumps(data), encoding="utf-8")
            staged.replace(ROOT / "usage.json")
