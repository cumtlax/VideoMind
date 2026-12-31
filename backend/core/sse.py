"""SSE 编码、游标解析和同步任务的进度转发。"""

import asyncio
import json
from contextvars import copy_context
from datetime import UTC, datetime
from uuid import UUID

from fastapi import HTTPException
from videomind.runtime.observability import span, trace_id

from .exceptions import ServiceError


async def stream_answer(run):
    """POST 请求内推送实时步骤。最终答案仍由 ChatService 校验并写库。"""
    loop = asyncio.get_running_loop()
    updates = asyncio.Queue()

    def execute():
        def send(item):
            if not loop.is_closed():
                loop.call_soon_threadsafe(updates.put_nowait, item)

        try:
            with span("sse.answer"):
                reply = run(lambda step: send(("agent.progress", step)))
            send(("agent.result", reply.model_dump(mode="json")))
        except ServiceError as exc:
            send(("agent.error", {"status": exc.status_code, "detail": exc.detail}))
        except Exception:  # noqa: BLE001 - 响应头已发出，错误事件不泄露模型或数据库原文
            send(("agent.error", {"status": 503, "detail": "暂时无法完成回答，请查看历史记录后再试。"}))

    # 后端处理不因切换会话而中断。此请求的事件队列不会被其他用户读取。
    task = loop.run_in_executor(None, copy_context().run, execute)
    while True:
        try:
            kind, data = await asyncio.wait_for(updates.get(), timeout=12)
        except TimeoutError:
            yield ": keep-alive\n\n"
            continue
        if kind != "agent.progress":
            data = {**data, "trace_id": trace_id()}
        yield encode(kind, data)
        if kind != "agent.progress":
            await task
            return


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


def event_id(position: tuple[datetime, UUID]) -> str:
    stamp, row_id = position
    return f"{stamp.astimezone(UTC).isoformat()}|{row_id}"


def encode(event: str, data: dict, *, identifier: str | None = None) -> str:
    lines = []
    if identifier:
        lines.append(f"id: {identifier}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(lines) + "\n\n"


async def stream_events(events):
    async for kind, data, identifier in events:
        yield encode(kind, data, identifier=event_id(identifier) if identifier else None)
