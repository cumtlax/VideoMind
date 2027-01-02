"""只接收当前输入中的来源，先提交数据库事务，再尝试通知 Worker。"""

from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import pika

from videomind.config import asr_model
from videomind.runtime.observability import span
from videomind.storage import cache
from videomind.storage.repositories import TaskRepository
from videomind.video.online import canonical_url, complete_url
from videomind.video.transcription import ASR_VERSION
from videomind.workflow.media import sidecar
from videomind.workflow.queue import TaskPublisher


@dataclass(frozen=True)
class TaskSubmission:
    video_id: UUID
    task_id: UUID
    reused: bool
    message: str


def submit_task(conversation_id, source, *, display_name=None, attachment=None):
    with span("video.submit", conversation_id=conversation_id) as meta:
        result = _submit(conversation_id, source, display_name, attachment)
        meta.update(task_id=result.task_id,video_id=result.video_id,reused=result.reused)
        return result


def _submit(conversation_id, source, display_name, attachment):
    source = complete_url(source)
    if source.lower().startswith(("http://", "https://")):
        source = canonical_url(source)
        kind, title = "ONLINE", urlsplit(source).hostname
        identity = source
    else:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise ValueError("找不到本地视频或字幕文件")
        source, kind, title = str(path), "LOCAL", display_name or path.stem
        identity = [(path.stat().st_size, path.stat().st_mtime_ns)]
        track = sidecar(path)
        if track and track != path:
            identity.append((track.name, track.stat().st_size, track.stat().st_mtime_ns))
    fingerprint = sha256(f"stage4-cue:{ASR_VERSION}:{asr_model()}:{identity}".encode()).hexdigest()
    video_id, task_id, reused = TaskRepository().register(
        conversation_id, source, kind, title, fingerprint, attachment=attachment
    )
    key = cache.digest(source) if kind == "ONLINE" else cache.local_key(path)
    cache.record(key, "任务", reused, video_id=video_id)
    if reused:
        return TaskSubmission(video_id, task_id, True, "已复用已有任务")
    publisher = None
    try:
        publisher = TaskPublisher()
        if publisher.submit(task_id):
            return TaskSubmission(video_id, task_id, False, "已提交后台解析")
    except (pika.exceptions.AMQPError, OSError, ValueError):
        return TaskSubmission(video_id, task_id, False, "已登记，等待 Worker 补发")
    finally:
        if publisher:
            with suppress(pika.exceptions.AMQPError, OSError):
                publisher.queue.close()
    return TaskSubmission(video_id, task_id, False, "已登记，等待后台调度")


def submit(conversation_id, source):
    result = submit_task(conversation_id, source)
    return result.video_id, result.message
