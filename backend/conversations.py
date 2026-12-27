"""会话管理和历史数据只读视图。"""

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, StringConstraints
from videomind.storage.accounts import Workspace

from .auth import Viewer
from .media import display

router = APIRouter(prefix="/api/conversations", tags=["会话"])


class Title(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$")
    ]


class Conversation(BaseModel):
    id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class Message(BaseModel):
    evidence: list
    files: list[str]
    id: UUID
    turn_id: UUID | None
    role: str
    content: str
    status: str
    created_at: datetime


class Video(BaseModel):
    id: UUID
    title: str
    duration_ms: int | None
    status: str
    current: bool
    task_id: UUID
    source_type: str
    total_parts: int
    completed_parts: int


def workspace(user: Viewer):
    return Workspace(user.id)


Owned = Annotated[Workspace, Depends(workspace)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]


def require_owned(result):
    if result is None or result is False:
        raise HTTPException(404, "会话不存在")
    return result


@router.post("", status_code=201, response_model=Conversation)
def create(body: Title, space: Owned):
    return space.create(body.title)


@router.get("", response_model=list[Conversation])
def conversations(space: Owned, limit: Limit = 30, offset: Offset = 0):
    return space.conversations(limit, offset)


@router.get("/{conversation_id}", response_model=Conversation)
def get(conversation_id: UUID, space: Owned):
    return require_owned(space.get(conversation_id))


@router.patch("/{conversation_id}", response_model=Conversation)
def rename(conversation_id: UUID, body: Title, space: Owned):
    return require_owned(space.rename(conversation_id, body.title))


@router.delete("/{conversation_id}", status_code=204)
def delete(conversation_id: UUID, space: Owned):
    require_owned(space.delete(conversation_id))
    return Response(status_code=204)


@router.get("/{conversation_id}/messages", response_model=list[Message])
def messages(conversation_id: UUID, space: Owned, limit: Limit = 50, offset: Offset = 0):
    rows = require_owned(space.messages(conversation_id, limit, offset))
    for row in rows:
        row["content"], row["files"] = display(row["content"], row.pop("artifacts"))
    return rows


@router.get("/{conversation_id}/videos", response_model=list[Video])
def videos(conversation_id: UUID, space: Owned):
    return require_owned(space.videos(conversation_id))
