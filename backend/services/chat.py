import asyncio
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from hashlib import sha256
from uuid import UUID, uuid5

from filelock import Timeout
from openai import APIError
from pydantic import ValidationError
from videomind.generation.visualization import Visualization
from videomind.runtime.model import Usage, service_error
from videomind.runtime.resources import CapacityTimeout
from videomind.runtime.telemetry import observe_progress
from videomind.service import ChatReply, ChatService
from videomind.storage import cache, learning as learning_store
from videomind.storage.accounts import Workspace
from videomind.storage.database import DatabaseError

from ..core.exceptions import ServiceError
from ..schemas.chat import AskRequest, AskResponse, UsageResponse
from .learning import validate_context


def usage(value: Usage) -> UsageResponse:
    return UsageResponse(
        calls=value.calls,
        measured=value.measured,
        input_tokens=value.inputs,
        output_tokens=value.outputs,
        total_tokens=value.inputs + value.outputs,
        duration_ms=value.duration_ms,
    )


def stored_usage(artifacts) -> dict | None:
    """兼容 Agent 的 Usage 快照和接口格式。统计不完整时仍返回消息正文。"""
    for item in artifacts:
        raw = item.get("usage") if isinstance(item, dict) else None
        if not isinstance(raw, dict):
            continue
        calls = raw.get("calls")
        measured = raw.get("measured")
        inputs = raw.get("inputs", raw.get("input_tokens"))
        outputs = raw.get("outputs", raw.get("output_tokens"))
        duration = raw.get("duration_ms", 0)
        if not all(type(n) is int and n >= 0 for n in (calls, measured, inputs, outputs, duration)):
            continue
        if measured <= calls:
            value = Usage(calls=calls, measured=measured, inputs=inputs, outputs=outputs, duration_ms=duration)
            return usage(value).model_dump()
    return None


def visualizations(artifacts):
    """历史中不兼容的演示不影响其余消息和正文。"""
    result = []
    for item in artifacts:
        if "visualization" in item:
            try:
                result.append(Visualization.model_validate(item["visualization"]).model_dump())
            except ValidationError:
                continue
    return result


def learning_artifacts(artifacts):
    """消息与响应中的学习产物引用（id/版本/来源标签）。"""
    return learning_store.drafts_from_artifacts(artifacts)


def visualization_command(artifacts) -> dict | None:
    """只取最近一条定位指令；历史与后台续答不会自动执行。"""
    for item in reversed(list(artifacts or ())):
        if isinstance(item, dict) and isinstance(item.get("visualization_command"), dict):
            return item["visualization_command"]
    return None


def ask_response(reply: ChatReply) -> AskResponse:
    return AskResponse(
        turn_id=reply.turn_id,
        answer=reply.text,
        visualizations=visualizations(reply.artifacts),
        learning_artifacts=learning_artifacts(reply.artifacts),
        visualization_command=visualization_command(reply.artifacts),
        status=reply.wait_status or "COMPLETED",
        wait_status=reply.wait_status,
        evidence=reply.evidence,
        usage=usage(reply.usage),
    )


def request_signature(body: AskRequest) -> str:
    """旧签名兼容：新增可空字段缺省或为 null 时仅排除该字段，其余字段保持原序列化。"""
    if body.visualization_context is None:
        payload = body.model_dump_json(exclude={"visualization_context"})
    else:
        payload = body.model_dump_json()
    return sha256(payload.encode()).hexdigest()


def bind_request(chat: ChatService, body: AskRequest):
    if body.request_id:
        store = chat.store
        store.client_turn = uuid5(chat.conversation_id, body.request_id.hex)
        store.signature = request_signature(body)
        saved = store.replay()
        if saved:
            signature, status, answer, evidence, artifacts = saved
            if signature != store.signature:
                raise ServiceError(409, "请求编号已用于其他问题，请重新发送。")
            if status != "COMPLETED":
                text = "自动回答未完成，请重新提问。" if status == "FAILED" else "问题已保存，正在等待自动回答。"
                return ask_response(ChatReply(store.client_turn, text, Usage(), wait_status=status))
            return AskResponse(turn_id=store.client_turn, answer=answer,
                               status=status, evidence=evidence, visualizations=visualizations(artifacts),
                               learning_artifacts=learning_artifacts(artifacts),
                               usage=stored_usage(artifacts) or usage(Usage()))
    if body.video_id or body.submitted_task_id:
        row = next((r for r in chat.videos() if r.id == body.video_id), None)
        if row is None:
            raise ServiceError(404, "当前会话中找不到该视频。")
        if body.submitted_task_id and body.submitted_task_id != row.task_id:
            raise ServiceError(409, "视频任务已变化，请刷新后重试。")
        chat.current_video_id = row.id
        chat.submitted_task = body.submitted_task_id
    return None


def run_answer(conversation_id: UUID, body: AskRequest, progress=None):
    try:
        with cache.lock(f"chat-{conversation_id}", timeout=0):
            chat = ChatService(conversation_id, vision=body.vision)
            cached = bind_request(chat, body)
            if cached is not None:
                return cached
            with observe_progress(progress) if progress is not None else nullcontext():
                ref = body.visualization_context
                if ref is None:
                    reply = chat.ask(body.content)
                else:
                    detail = validate_context(conversation_id, ref)
                    reply = chat.ask(body.content, ref.model_dump(mode="json"), validated_trace=detail)
    except Timeout:
        raise ServiceError(409, "当前会话正在生成回答，请稍后再试") from None
    except CapacityTimeout:
        raise ServiceError(503, "模型请求繁忙，请稍后再试", headers={"Retry-After":"2"}) from None
    except DatabaseError:
        raise
    except ValueError:
        raise ServiceError(400, "回答未能完成，请检查模型配置或重新提问") from None
    except APIError as exc:
        raise ServiceError(503, service_error(exc)) from None
    except (OSError, RuntimeError) as exc:
        raise ServiceError(503, f"暂时无法完成回答（{type(exc).__name__}）") from None
    return ask_response(reply)


def event_type(row) -> str | None:
    if row["role"] == "ASSISTANT" and row["status"] == "COMPLETED":
        return "message.completed"
    if row["role"] != "USER":
        return None
    if any(item.get("upload") for item in row.get("artifacts", [])):
        return "message.uploaded"
    return {
        "WAITING_FOR_VIDEO": "message.waiting",
        "READY_TO_RUN": "message.processing",
        "RUNNING": "message.processing",
        "FAILED": "message.failed",
    }.get(row["status"])


def message_data(row) -> dict:
    return {
        "visualizations": visualizations(row["artifacts"]),
        "learning_artifacts": learning_artifacts(row["artifacts"]),
        "steps": next((item["steps"] for item in row["artifacts"] if "steps" in item), []),
        "message_id": str(row["id"]),
        "turn_id": str(row["turn_id"] or row["id"]),
        "question": row["content"] if row["role"] == "USER" else None,
        "answer": row["content"] if row["role"] == "ASSISTANT" else None,
        "status": row["status"],
        "error": row["reply_error"],
        "evidence": row["evidence"] if row["role"] == "ASSISTANT" else [],
        "usage": stored_usage(row["artifacts"]),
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
