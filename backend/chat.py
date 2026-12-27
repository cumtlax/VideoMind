"""Web 对话接口和数据库游标 SSE。"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from filelock import Timeout
from openai import APIError
from pydantic import BaseModel, ConfigDict, StringConstraints
from videomind.core.runtime import Usage
from videomind.service import ChatReply, ChatService
from videomind.storage import cache
from videomind.storage.accounts import Workspace
from videomind.storage.database import DatabaseError

from .auth import Viewer, owned_space
from .media import display

router = APIRouter(prefix="/api/conversations", tags=["对话"])


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]
    vision: bool = False


class UsageResponse(BaseModel):
    calls: int
    measured: int
    input_tokens: int
    output_tokens: int
    total_tokens: int


class AskResponse(BaseModel):
    turn_id: UUID
    answer: str
    status: str
    wait_status: str | None = None
    evidence: list
    files: list[str]
    usage: UsageResponse


def usage(value: Usage) -> UsageResponse:
    return UsageResponse(
        calls=value.calls,
        measured=value.measured,
        input_tokens=value.inputs,
        output_tokens=value.outputs,
        total_tokens=value.inputs + value.outputs,
    )


def ask_response(reply: ChatReply) -> AskResponse:
    text, files = display(reply.text, reply.artifacts)
    return AskResponse(
        turn_id=reply.turn_id,
        answer=text,
        files=files,
        status=reply.wait_status or "COMPLETED",
        wait_status=reply.wait_status,
        evidence=reply.evidence,
        usage=usage(reply.usage),
    )


@router.post("/{conversation_id}/messages", response_model=AskResponse)
def ask(conversation_id: UUID, body: AskRequest, user: Viewer):
    owned_space(user, conversation_id)
    try:
        with cache.lock(f"chat-{conversation_id}", timeout=0):
            reply = ChatService(conversation_id, vision=body.vision).ask(body.content)
    except Timeout:
        raise HTTPException(409, "当前会话正在生成回答，请稍后再试") from None
    except DatabaseError:
        raise
    except ValueError:
        raise HTTPException(400, "回答未能完成，请检查模型配置或重新提问") from None
    except (APIError, OSError, RuntimeError) as exc:
        raise HTTPException(503, f"暂时无法完成回答（{type(exc).__name__}）") from None
    return ask_response(reply)


def cursor(value: str | None) -> tuple[datetime, UUID]:
    if not value:
        return datetime.now(UTC), UUID(int=0)
    try:
        stamp, raw_id = value.split("|", 1)
        parsed = datetime.fromisoformat(stamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC), UUID(raw_id)
    except (ValueError, TypeError):
        raise HTTPException(400, "Last-Event-ID 格式无效") from None


def event_id(row) -> str:
    return f"{row['updated_at'].astimezone(UTC).isoformat()}|{row['id']}"


def event_type(row) -> str | None:
    if row["role"] == "ASSISTANT" and row["status"] == "COMPLETED":
        return "message.completed"
    if row["role"] != "USER":
        return None
    return {
        "WAITING_FOR_VIDEO": "message.waiting",
        "READY_TO_RUN": "message.processing",
        "RUNNING": "message.processing",
        "FAILED": "message.failed",
    }.get(row["status"])


def encode(event: str, data: dict, *, identifier: str | None = None) -> str:
    lines = []
    if identifier:
        lines.append(f"id: {identifier}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines) + "\n\n"


def message_data(row) -> dict:
    text, files = display(row["content"], row["artifacts"])
    return {
        "files": files,
        "message_id": str(row["id"]),
        "turn_id": str(row["turn_id"] or row["id"]),
        "question": row["content"] if row["role"] == "USER" else None,
        "answer": text if row["role"] == "ASSISTANT" else None,
        "status": row["status"],
        "error": row["reply_error"],
        "evidence": row["evidence"] if row["role"] == "ASSISTANT" else [],
    }


def progress_key(row):
    return (
        str(row.id),
        str(row.task_id),
        row.status,
        row.current_stage,
        row.total_parts,
        row.completed_parts,
        row.error_message,
    )


async def stream_events(
    space: Workspace,
    conversation_id: UUID,
    position: tuple[datetime, UUID],
    timeout: float,
):
    after, after_id = position
    started = time.monotonic()
    snapshot = set()
    yield encode("connected", {"conversation_id": str(conversation_id)})
    while time.monotonic() - started < timeout:
        rows = await asyncio.to_thread(space.event_messages, conversation_id, after, after_id)
        for row in rows:
            after, after_id = row["updated_at"].astimezone(UTC), row["id"]
            kind = event_type(row)
            if kind:
                yield encode(kind, message_data(row), identifier=event_id(row))
        videos = await asyncio.to_thread(space.videos, conversation_id)
        if videos is None:
            return
        current = {progress_key(row) for row in videos}
        for row in videos:
            if progress_key(row) not in snapshot:
                yield encode(
                    "video.progress",
                    {
                        "video_id": str(row.id),
                        "task_id": str(row.task_id),
                        "status": row.status,
                        "current_stage": row.current_stage,
                        "total_parts": row.total_parts,
                        "completed_parts": row.completed_parts,
                        "progress": (row.completed_parts / row.total_parts if row.total_parts else 0.0),
                        "error": row.error_message,
                    },
                )
        snapshot = current
        await asyncio.sleep(0 if len(rows) == 100 else 0.8)


@router.get("/{conversation_id}/events")
def events(
    request: Request,
    conversation_id: UUID,
    user: Viewer,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    timeout: Annotated[int, Query(ge=1, le=120)] = 30,
):
    space = owned_space(user, conversation_id)
    position = cursor(last_event_id)
    return StreamingResponse(
        stream_events(space, conversation_id, position, min(timeout, request.state.expires - time.time())),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
