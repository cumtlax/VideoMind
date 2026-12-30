from uuid import UUID

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse

from ..core.dependencies import Owned, PlaybackOwner, Viewer, workspace
from ..core.security import issue_media_ticket
from ..services import media

router = APIRouter(prefix="/api/media", tags=["播放与生成文件"])


@router.post("/{conversation_id}/{video_id}/select")
def select(conversation_id: UUID, video_id: UUID, space: Owned):
    media.select(space, conversation_id, video_id)
    return {"current": video_id}


@router.post("/{conversation_id}/{video_id}/play")
def prepare(conversation_id: UUID, video_id: UUID, user: Viewer, request: Request, response: Response):
    url = media.external_url(workspace(user), conversation_id, video_id)
    if url:
        return {"external": url}
    ticket = issue_media_ticket(request.app.state.auth, user.id, request.state.expires)
    response.set_cookie(
        "vm_media",
        ticket,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
        path="/api/media",
    )
    return {"external": None}


@router.delete("/session", status_code=204)
def logout(response: Response):
    response.delete_cookie("vm_media", path="/api/media")


@router.get("/{conversation_id}/{video_id}/stream")
def stream(conversation_id: UUID, video_id: UUID, owner: PlaybackOwner):
    file = media.stream_path(owner, conversation_id, video_id)
    return FileResponse(
        file, headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
    )
