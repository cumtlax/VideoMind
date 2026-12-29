import asyncio
import time
from datetime import UTC, datetime
from uuid import UUID

from filelock import Timeout
from openai import APIError
from videomind.core.resources import CapacityTimeout
from videomind.core.runtime import Usage
from videomind.core.telemetry import observe_progress
from videomind.service import ChatReply, ChatService
from videomind.storage import cache
from videomind.storage.accounts import Workspace
from videomind.storage.database import DatabaseError

from ..core.exceptions import ServiceError
from ..schemas.chat import AskRequest, AskResponse, UsageResponse
from .media import display


def usage(value: Usage) -> UsageResponse:
    return UsageResponse(
        calls=value.calls,
        measured=value.measured,
        input_tokens=value.inputs,
        output_tokens=value.outputs,
        total_tokens=value.inputs + value.outputs,
        duration_ms=value.duration_ms,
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


def run_answer(conversation_id: UUID, body: AskRequest, progress=None):
    try:
        with cache.lock(f"chat-{conversation_id}", timeout=0):
            chat = ChatService(conversation_id, vision=body.vision)
            if progress is None:
                reply = chat.ask(body.content)
            else:
                with observe_progress(progress):
                    reply = chat.ask(body.content)
    except Timeout:
        raise ServiceError(409, "当前会话正在生成回答，请稍后再试") from None
    except CapacityTimeout:
        raise ServiceError(503, "模型请求繁忙，请稍后再试", headers={"Retry-After":"2"}) from None
    except DatabaseError:
        raise
    except ValueError:
        raise ServiceError(400, "回答未能完成，请检查模型配置或重新提问") from None
    except (APIError, OSError, RuntimeError) as exc:
        raise ServiceError(503, f"暂时无法完成回答（{type(exc).__name__}）") from None
    return ask_response(reply)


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


def message_data(row) -> dict:
    text, files = display(row["content"], row["artifacts"])
    usage = next(
        (item.get("usage") for item in row["artifacts"] if isinstance(item, dict) and item.get("usage")),
        None,
    )
    return {
        "files": files,
        "steps": next((item["steps"] for item in row["artifacts"] if "steps" in item), []),
        "message_id": str(row["id"]),
        "turn_id": str(row["turn_id"] or row["id"]),
        "question": row["content"] if row["role"] == "USER" else None,
        "answer": text if row["role"] == "ASSISTANT" else None,
        "status": row["status"],
        "error": row["reply_error"],
        "evidence": row["evidence"] if row["role"] == "ASSISTANT" else [],
        "usage": usage,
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
    yield "connected", {"conversation_id": str(conversation_id)}, None
    while time.monotonic() - started < timeout:
        rows = await asyncio.to_thread(space.event_messages, conversation_id, after, after_id)
        for row in rows:
            after, after_id = row["updated_at"].astimezone(UTC), row["id"]
            kind = event_type(row)
            if kind:
                yield kind, message_data(row), (after, after_id)
        videos = await asyncio.to_thread(space.videos, conversation_id)
        if videos is None:
            return
        current = {progress_key(row) for row in videos}
        for row in videos:
            if progress_key(row) not in snapshot:
                yield (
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
                    None,
                )
        snapshot = current
        await asyncio.sleep(0 if len(rows) == 100 else 0.8)
