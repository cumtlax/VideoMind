"""按 PCM 复用百炼最终句。内容随各来源清理，调用保护只记录短期摘要和计数。"""
import json
import logging
import os
import re
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from videomind.storage import cache

LOG = logging.getLogger(__name__)
MAX_POSTS = 3
COOLDOWN = 600


class SubmissionStopped(ValueError):
    """已用完请求预算或提交结果未知，禁止 Worker 自动重放。"""


def identity(host, model, rate, pcm):
    # 修改服务端语义参数时更新版本。本地切句、视频时长、路径和时间偏移不参与。
    scope = cache.digest(f"fun-asr-http:1:{host}:{model}:vad=true:{rate}:s16le")
    return scope, sha256(scope.encode() + pcm).hexdigest()


def write(path, data):
    if not cache.safe(path):
        raise SubmissionStopped("ASR 缓存路径无效")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        staged.replace(path)


def _index():
    cache.layout()
    path = cache.ROOT / "asr-index"
    if not cache.safe(path):
        raise SubmissionStopped("无效 ASR 索引目录")
    path.mkdir(exist_ok=True)
    return path


def _marker(folder, key):
    if folder.parent not in (cache.ROOT / "videos", cache.ROOT / "sources") or not cache.KEY.fullmatch(folder.name):
        return None
    if not re.fullmatch("[a-f0-9]{64}", key):
        raise SubmissionStopped("无效 ASR 索引键")
    shard = _index() / key[:2]
    if not cache.safe(shard):
        raise SubmissionStopped("无效 ASR 索引路径")
    shard.mkdir(exist_ok=True)
    bucket = shard / key
    if not cache.safe(bucket):
        raise SubmissionStopped("无效 ASR 索引路径")
    bucket.mkdir(exist_ok=True)
    return bucket / f"{folder.parent.name}-{folder.name}"


def _add(folder, key):
    marker = _marker(folder, key)
    if marker is not None and cache.safe(marker) and not marker.exists():
        try:
            marker.touch()
        except FileNotFoundError:
            # 清理其他来源时可能刚好删除空桶。
            _marker(folder, key).touch()


def rebuild_index():
    """可重复补建。索引只记录来源，命中后仍须校验原文件。"""
    with cache.lock("asr-index", timeout=-1):
        ready = _index() / "ready"
        ready.unlink(missing_ok=True)
        count = 0
        for kind in ("videos", "sources"):
            for folder in (cache.ROOT / kind).iterdir():
                if cache.KEY.fullmatch(folder.name) and cache.safe(folder) and folder.is_dir():
                    for path in folder.glob("asr-*.json"):
                        if cache.safe(path) and cache.managed(kind, path.name):
                            _add(folder, path.stem[4:])
                            count += 1
        ready.touch()
        return count


def candidates(folder, key):
    name = f"asr-{key}.json"
    yield folder / name
    index = _index()
    if not (index / "ready").is_file():
        rebuild_index()
    shard = index / key[:2]
    bucket = shard / key
    if not cache.safe(shard) or not cache.safe(bucket):
        raise SubmissionStopped("无效 ASR 索引路径")
    try:
        markers = list(bucket.iterdir())
    except FileNotFoundError:
        return
    for marker in markers:
        match = re.fullmatch(r"(videos|sources)-([a-f0-9]{24})", marker.name)
        if not match or not cache.safe(marker):
            continue
        other = cache.ROOT / match[1] / match[2]
        if other != folder and cache.safe(other):
            yield other / name


def _checksum(sentences):
    return sha256(json.dumps(sentences, ensure_ascii=False).encode()).hexdigest()


def save(folder, key, sentences):
    _add(folder, key)
    write(folder / f"asr-{key}.json", {
        "key": key, "sentences": sentences, "checksum": _checksum(sentences),
    })


def lookup(folder, key, decode):
    target = folder / f"asr-{key}.json"
    for path in candidates(folder, key):
        if not path.is_file() or not cache.safe(path):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            if data["key"] != key or not isinstance(data["sentences"], list):
                continue
            if data.get("checksum") != _checksum(data["sentences"]):
                continue
            rows = decode(data["sentences"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if path != target:
            _add(folder, key)
            write(target, data)
        return rows
    return None


def _state():
    path = cache.ROOT / "asr-usage.json"
    if not cache.safe(path):
        raise SubmissionStopped("无效的 ASR 用量文件")
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def record(scope, key, duration, event, *, status=None):
    """发送前持久化占位。进程退出或读取超时后，同一音频暂不重新提交。"""
    with cache.lock("asr-usage"):
        now = time.time()
        data = _state()
        group = data.setdefault("guards", {}).setdefault(scope, {})
        active = group["blocks"] = {
            k: v for k, v in group.get("blocks", {}).items() if v["until"] > now
        }
        stats = data.setdefault("months", {}).setdefault(time.strftime("%Y-%m"), {})
        block = active.get(key, {})
        error = None
        if event == "post":
            if group.get("open", 0) > now:
                error = "ASR 服务连续异常，暂时停止提交，请稍后重试"
            elif block.get("pending") or block.get("count", 0) >= MAX_POSTS:
                error = "此音频已提交，结果未知或达到重试上限，冷却后再手动重试"
            if error:
                event = "blocked"
            else:
                if block:
                    stats["repeat"] = stats.get("repeat", 0) + 1
                    LOG.warning("ASR 重复提交 %s，第 %d 次", key[:12], block["count"] + 1)
                active[key] = {"count": block.get("count", 0) + 1, "until": now + COOLDOWN, "pending": True}
        elif event in ("success", "hit"):
            active.pop(key, None)
            if event == "success":
                group["failures"] = 0
        elif event in ("failure", "uncertain", "rejected"):
            block["pending"] = event == "uncertain"
            if event == "uncertain":
                block["until"] = now + COOLDOWN
            if event != "rejected":
                group["failures"] = group.get("failures", 0) + 1
                if group["failures"] >= MAX_POSTS:
                    group.update(open=now + 60, failures=0)
        stats[event] = stats.get(event, 0) + 1
        if status is not None:
            label = f"http_{status}"
            stats[label] = stats.get(label, 0) + 1
        if event in ("post", "hit", "success"):
            field = event + "_seconds"
            stats[field] = round(stats.get(field, 0) + duration, 6)
        write(cache.ROOT / "asr-usage.json", data)
        if error:
            raise SubmissionStopped(error)


def report():
    month = time.strftime("%Y-%m")
    with cache.lock("asr-usage"):
        stats = _state().get("months", {}).get(month, {})
    try:
        price = float(os.getenv("VIDEOMIND_ASR_PRICE_PER_SECOND", "0.00033"))
    except ValueError:
        price = 0.00033
    seconds = stats.get("post_seconds", 0)
    return (
        f"ASR {month} 开始提交 {stats.get('post', 0)} 次，{seconds:.2f} 秒，"
        f"按提交时长估算 ¥{seconds * price:.4f}（含失败尝试，非账单）\n"
        f"有效响应 {stats.get('success', 0)} 次，原始句缓存命中 {stats.get('hit', 0)} 次"
        f"（{stats.get('hit_seconds', 0):.2f} 秒），短期重复提交 {stats.get('repeat', 0)} 次，"
        f"结果未知 {stats.get('uncertain', 0)} 次，拦截 {stats.get('blocked', 0)} 次"
    )
