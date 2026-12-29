from uuid import UUID

from fastapi import APIRouter, Response

from ..core.dependencies import Limit, Offset, Owned
from ..schemas.conversations import Conversation, Message, Title, Video
from ..services import conversations as service

router = APIRouter(prefix="/api/conversations", tags=["会话"])


@router.post("", status_code=201, response_model=Conversation)
def create(body: Title, space: Owned):
    return service.create(space, body)


@router.get("", response_model=list[Conversation])
def conversations(space: Owned, limit: Limit = 30, offset: Offset = 0):
    return service.conversations(space, limit, offset)


@router.get("/{conversation_id}", response_model=Conversation)
def get(conversation_id: UUID, space: Owned):
    return service.get(space, conversation_id)


@router.patch("/{conversation_id}", response_model=Conversation)
def rename(conversation_id: UUID, body: Title, space: Owned):
    return service.rename(space, conversation_id, body)


@router.delete("/{conversation_id}", status_code=204)
def delete(conversation_id: UUID, space: Owned):
    service.delete(space, conversation_id)
    return Response(status_code=204)


@router.get("/{conversation_id}/messages", response_model=list[Message])
def messages(conversation_id: UUID, space: Owned, limit: Limit = 50, offset: Offset = 0):
    return service.messages(space, conversation_id, limit, offset)


@router.get("/{conversation_id}/videos", response_model=list[Video])
def videos(conversation_id: UUID, space: Owned):
    return service.videos(space, conversation_id)
