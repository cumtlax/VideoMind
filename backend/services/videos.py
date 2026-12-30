from contextlib import suppress
from pathlib import PureWindowsPath
from typing import BinaryIO
from urllib.parse import urlsplit
from uuid import UUID

import pika
from videomind.storage import cache
from videomind.storage.accounts import Workspace
from videomind.storage.database import DatabaseError
from videomind.video.online import canonical_url
from videomind.workflow.queue import TaskPublisher
from videomind.workflow.tasks import TaskSubmission, submit_task

from ..core.exceptions import ServiceError
from ..core.files import save_upload
from ..schemas.videos import URLSource, VideoInfo


def percent(total: int, completed: int) -> float:
    if total <= 0:
        return 0.0
    return round(min(1.0, max(0.0, completed / total)), 4)


def info(row, *, message=None) -> VideoInfo:
    return VideoInfo(**row, progress=percent(row["total_parts"], row["completed_parts"]), message=message)


def submit_source(space: Workspace, conversation_id: UUID, source: str, *, filename=None):
    try:
        result: TaskSubmission = submit_task(
            conversation_id, source,
            display_name=PureWindowsPath(filename).stem.strip()[:120] if filename else None,
            attachment=filename or (source if source.startswith("https://") else None),
        )
    except DatabaseError:
        raise
    except (OSError, ValueError):
        raise ServiceError(400, "无法登记视频，请检查视频来源与会话状态") from None
    # 一个视频可以属于多个会话，必须返回本次登记或复用的任务。
    row = space.video_task(result.video_id, result.task_id)
    if not row:
        raise ServiceError(500, "视频任务已提交，但无法读取任务状态")
    return info(row, message=result.message)


def upload_video(
    space: Workspace, owner: UUID, conversation_id: UUID, file: BinaryIO, filename: str | None
):
    with cache.lock(f"uploads-{owner}", timeout=-1):
        try:
            path = save_upload(file, filename, owner)
        except ValueError as exc:
            raise ServiceError(400, str(exc)) from None
        # 浏览器可能附带 Windows 风格路径，即使服务端运行在 Linux。
        name = PureWindowsPath(filename or "视频").name
        return submit_source(space, conversation_id, str(path), filename=name)


def submit_url(space: Workspace, body: URLSource):
    try:
        url = canonical_url(str(body.url))
    except ValueError as exc:
        raise ServiceError(400, str(exc)) from None
    if urlsplit(url).hostname not in (
        "www.bilibili.com",
        "www.youtube.com",
        "www.douyin.com",
    ) or not url.startswith(
        (
            "https://www.bilibili.com/video/",
            "https://www.youtube.com/watch?v=",
            "https://www.douyin.com/video/",
        )
    ):
        raise ServiceError(400, "请输入哔哩哔哩、YouTube 或抖音的单条视频链接")
    return submit_source(space, body.conversation_id, url)


def videos(space: Workspace, limit: int, offset: int):
    rows = space.user_videos(limit, offset)
    return [info(row) for row in rows]


def video(space: Workspace, video_id: UUID, task_id: UUID | None):
    row = space.video_task(video_id, task_id)
    if not row:
        raise ServiceError(404, "视频不存在")
    return info(row)


def cancel(space: Workspace, video_id: UUID, task_id: UUID | None):
    row = space.video_task(video_id, task_id)
    if not row:
        raise ServiceError(404, "视频不存在")
    if row["status"] in {"PENDING", "RETRYING", "PARTIAL", "PAUSED"}:
        if space.cancel_video(video_id, row["task_id"]):
            return
        raise ServiceError(409, "任务状态已变化，请刷新后重试")
    raise ServiceError(409, "当前任务不能取消，请保留已完成资料或重新提交")


def pause(space: Workspace, video_id: UUID, task_id: UUID | None):
    row = space.video_task(video_id, task_id)
    if not row:
        raise ServiceError(404, "视频不存在")
    if row["status"] not in {"PENDING", "PROCESSING", "PARTIAL", "RETRYING"}:
        raise ServiceError(409, "当前任务不能暂停")
    if not space.pause_video(video_id, row["task_id"]):
        raise ServiceError(409, "任务状态已变化，请刷新后重试")
    return info(space.video_task(video_id, row["task_id"]))


def resume(space: Workspace, video_id: UUID, task_id: UUID | None):
    row = space.video_task(video_id, task_id)
    if not row:
        raise ServiceError(404, "视频不存在")
    if row["status"] != "PAUSED":
        raise ServiceError(409, "当前任务不在暂停状态")
    if not space.resume_video(video_id, row["task_id"]):
        raise ServiceError(409, "任务状态已变化，请刷新后重试")
    publisher = None
    try:
        publisher = TaskPublisher()
        publisher.submit(row["task_id"])
    except (pika.exceptions.AMQPError, OSError, ValueError):
        pass
    finally:
        if publisher:
            with suppress(pika.exceptions.AMQPError, OSError):
                publisher.queue.close()
    return info(space.video_task(video_id, row["task_id"]))
