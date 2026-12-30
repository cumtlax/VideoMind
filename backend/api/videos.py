from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, Request, UploadFile

from ..core.dependencies import Limit, Offset, Owned, Viewer, owned_space
from ..schemas.videos import URLSource, VideoInfo, VideoListItem
from ..services import videos as video_service

router = APIRouter(prefix="/api/videos", tags=["视频"])


@router.post("/upload", response_model=VideoInfo, status_code=201)
def upload_video(
    request: Request,
    user: Viewer,
    conversation_id: Annotated[UUID, Form()],
    file: Annotated[UploadFile, File()],
):
    space = owned_space(user, conversation_id)
    try:
        with request.app.state.admission.request(user.id, "VIDEO"):
            return video_service.upload_video(
                space, user.id, conversation_id, file.file, file.filename
            )
    finally:
        file.file.close()


@router.post("/url", response_model=VideoInfo, status_code=201)
def submit_url(body: URLSource, user: Viewer, request: Request):
    space = owned_space(user, body.conversation_id)
    with request.app.state.admission.request(user.id, "VIDEO"):
        return video_service.submit_url(space, body)


@router.get("", response_model=list[VideoListItem])
def videos(space: Owned, limit: Limit = 30, offset: Offset = 0):
    return video_service.videos(space, limit, offset)


@router.get("/{video_id}", response_model=VideoInfo)
@router.get("/{video_id}/progress", response_model=VideoInfo)
def video(video_id: UUID, space: Owned, task_id: UUID | None = None):
    return video_service.video(space, video_id, task_id)


@router.delete("/{video_id}", status_code=204)
def cancel(video_id: UUID, space: Owned, task_id: UUID | None = None):
    return video_service.cancel(space, video_id, task_id)


@router.post("/{video_id}/pause", response_model=VideoInfo)
def pause(video_id: UUID, space: Owned, task_id: UUID | None = None):
    return video_service.pause(space, video_id, task_id)


@router.post("/{video_id}/resume", response_model=VideoInfo)
def resume(video_id: UUID, space: Owned, task_id: UUID | None = None):
    return video_service.resume(space, video_id, task_id)
