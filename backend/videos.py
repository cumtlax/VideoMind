"""视频来源、解析任务和进度接口。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import AnyHttpUrl, BaseModel, ConfigDict
from videomind.storage.accounts import Workspace
from videomind.storage.database import DatabaseError
from videomind.video.online import canonical_url
from videomind.workflow.tasks import TaskSubmission, submit_task

from .auth import Viewer, owned_space
from .files import save_upload

router = APIRouter(prefix="/api/videos", tags=["视频"])
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]


class URLSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID
    url: AnyHttpUrl


class VideoListItem(BaseModel):
    video_id: UUID
    task_id: UUID
    title: str
    source_type: str
    duration_ms: int | None
    status: str
    current_stage: str | None
    total_parts: int
    completed_parts: int
    progress: float
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class VideoInfo(VideoListItem):
    message: str | None = None


def percent(total: int, completed: int) -> float:
    if total <= 0:
        return 0.0
    return round(min(1.0, max(0.0, completed / total)), 4)


def info(row, *, message=None) -> VideoInfo:
    return VideoInfo(**row, progress=percent(row["total_parts"], row["completed_parts"]), message=message)


def submit_source(
    space: Workspace, conversation_id: UUID, source: str, *, cleanup: Path | None = None, display_name=None
):
    try:
        result: TaskSubmission = submit_task(conversation_id, source, display_name=display_name)
    except DatabaseError:
        raise
    except (OSError, ValueError):
        if cleanup:
            cleanup.unlink(missing_ok=True)
        raise HTTPException(400, "无法登记视频，请检查视频来源与会话状态") from None
    # 一个视频可以属于多个会话，必须返回本次登记或复用的任务。
    row = space.video_task(result.video_id, result.task_id)
    if not row:
        raise HTTPException(500, "视频任务已提交，但无法读取任务状态")
    return info(row, message=result.message)


@router.post("/upload", response_model=VideoInfo, status_code=201)
def upload_video(
    user: Viewer,
    conversation_id: Annotated[UUID, Form()],
    file: Annotated[UploadFile, File()],
):
    space = owned_space(user, conversation_id)
    try:
        path = save_upload(file)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    finally:
        file.file.close()
    title = Path(file.filename or "视频").stem.strip()[:120] or "视频"
    return submit_source(space, conversation_id, str(path), cleanup=path, display_name=title)


@router.post("/url", response_model=VideoInfo, status_code=201)
def submit_url(body: URLSource, user: Viewer):
    space = owned_space(user, body.conversation_id)
    try:
        url = canonical_url(str(body.url))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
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
        raise HTTPException(400, "请输入哔哩哔哩、YouTube 或抖音的单条视频链接")
    return submit_source(space, body.conversation_id, url)


@router.get("", response_model=list[VideoListItem])
def videos(user: Viewer, limit: Limit = 30, offset: Offset = 0):
    rows = Workspace(user.id).user_videos(limit, offset)
    return [info(row) for row in rows]


@router.get("/{video_id}", response_model=VideoInfo)
@router.get("/{video_id}/progress", response_model=VideoInfo)
def video(video_id: UUID, user: Viewer, task_id: UUID | None = None):
    row = Workspace(user.id).video_task(video_id, task_id)
    if not row:
        raise HTTPException(404, "视频不存在")
    return info(row)


@router.delete("/{video_id}", status_code=204)
def cancel(video_id: UUID, user: Viewer, task_id: UUID | None = None):
    space = Workspace(user.id)
    row = space.video_task(video_id, task_id)
    if not row:
        raise HTTPException(404, "视频不存在")
    if row["status"] in {"PENDING", "RETRYING", "PARTIAL"}:
        if space.cancel_video(video_id, row["task_id"]):
            return
        raise HTTPException(409, "任务状态已变化，请刷新后重试")
    raise HTTPException(409, "当前任务不能取消，请保留已完成资料或重新提交")
