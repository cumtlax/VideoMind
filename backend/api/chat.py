import time
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import StreamingResponse

from ..core import sse
from ..core.dependencies import Viewer, owned_space
from ..schemas.chat import AskRequest, AskResponse
from ..services import chat

router = APIRouter(prefix="/api/conversations", tags=["对话"])


@router.post("/{conversation_id}/messages", response_model=AskResponse)
def ask(conversation_id: UUID, body: AskRequest, user: Viewer, request: Request):
    owned_space(user, conversation_id)

    def answer(progress=None):
        # SSE 断开后仍由真正运行问答的线程归还配额。
        with request.app.state.admission.request(user.id, "CHAT"):
            return chat.run_answer(conversation_id, body, progress)

    if "text/event-stream" in request.headers.get("accept", ""):
        return StreamingResponse(
            sse.stream_answer(answer),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    return answer()


@router.get("/{conversation_id}/events")
def events(
    request: Request,
    conversation_id: UUID,
    user: Viewer,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    timeout: Annotated[int, Query(ge=1, le=120)] = 30,
):
    space = owned_space(user, conversation_id)
    position = sse.cursor(last_event_id)
    return StreamingResponse(
        sse.stream_events(
            chat.stream_events(
                space,
                conversation_id,
                position,
                min(timeout, request.state.expires - time.time()),
            )
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
