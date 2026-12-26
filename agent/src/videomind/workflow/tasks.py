"""只接收当前输入中的来源，先提交数据库事务，再尝试通知 Worker。"""

from contextlib import suppress
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import pika

from videomind.config import asr_model
from videomind.storage import cache
from videomind.storage.repositories import TaskRepository
from videomind.video.online import canonical_url
from videomind.workflow.media import sidecar
from videomind.workflow.queue import TaskPublisher


def submit(conversation_id, source):
    if source.lower().startswith(("http://", "https://")):
        source = canonical_url(source)
        kind, title = "ONLINE", urlsplit(source).hostname
        identity = source
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError("找不到本地视频或字幕文件")
        source, kind, title = str(path), "LOCAL", path.stem
        identity = [(path.stat().st_size, path.stat().st_mtime_ns)]
        track = sidecar(path)
        if track and track != path:
            identity.append((track.name, track.stat().st_size, track.stat().st_mtime_ns))
    fingerprint = sha256(f"stage4-cue:{asr_model()}:{identity}".encode()).hexdigest()
    video_id, task_id, reused = TaskRepository().register(conversation_id, source, kind, title, fingerprint)
    key = cache.digest(source) if kind == "ONLINE" else cache.local_key(path)
    cache.record(key, "任务", reused, video_id=video_id)
    if reused:
        return video_id, "已复用已有任务"
    publisher = None
    try:
        publisher = TaskPublisher()
        if publisher.submit(task_id):
            return video_id, "已提交后台解析"
    except (pika.exceptions.AMQPError, OSError, ValueError):
        pass  # 任务和待投递标记已提交，Worker 可补发。
    finally:
        if publisher:
            with suppress(pika.exceptions.AMQPError, OSError):
                publisher.queue.close()
    return video_id, "已登记，等待 Worker 补发"
