"""请求和后台任务的关联标识。结构化日志只接受下方列明的元数据。"""

import json
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID, uuid4

_current = ContextVar("videomind_trace", default=(None, None))
_log = logging.getLogger("videomind.events")
_fields = frozenset(
    [
        "method",
        "route",
        "http_status",
        "status",
        "error",
        "elapsed_ms",
        "queue_ms",
        "stage",
        "step",
        "role",
        "model",
        "name",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "cached_tokens",
        "estimated_tokens",
        "schema_tokens",
        "fast",
        "item",
        "video_id",
        "task_id",
        "turn_id",
        "conversation_id",
        "generation",
        "outcome",
        "count",
        "parts",
        "completed_parts",
        "indexed",
        "reused",
        "retry_seconds",
        "part_number",
        "source_type",
        "mode",
        "call_count",
        "unmetered_calls",
        "evidence_count",
    ]
)


def trace_id():
    return _current.get()[0]


def span_id():
    return _current.get()[1]


def valid_id(value, width=32):
    if isinstance(value, UUID):
        value = value.hex
    if (
        isinstance(value, str)
        and re.fullmatch(f"[0-9a-fA-F]{{{width}}}", value)
        and int(value, 16)
    ):
        return value.lower()
    return None


class JsonLog(logging.Formatter):
    def __init__(self, service):
        super().__init__()
        self.service = service

    def format(self, record):
        data = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "service": self.service,
            "trace_id": trace_id(),
            "span_id": span_id(),
        }
        meta = getattr(record, "vm_event", None)
        if meta is None:
            # 使用静态格式模板，禁止把异常原文、URL、文件名等参数写入运行日志。
            data.update(
                event=record.name,
                message=re.sub(r"%[.0-9]*[dfs]", "…", str(record.msg)),
            )
        else:
            data.update(meta)
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def configure(service):
    logger = logging.getLogger("videomind")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLog(service))
    logger.handlers[:] = [handler]
    logger.propagate = False
    logger.setLevel(
        logging.INFO
        if os.getenv("VIDEOMIND_TRACE_LOGS", "1") == "1"
        else logging.WARNING
    )
    # 默认访问日志保留原始 URL。改用 ASGI 记录路由模板，避免重复或泄漏查询参数。
    if service == "api":
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


@contextmanager
def trace(value=None, parent=None):
    token = _current.set((valid_id(value) or uuid4().hex, valid_id(parent, 16)))
    try:
        yield trace_id()
    finally:
        _current.reset(token)


@contextmanager
def span(event, **fields):
    """每次进入都建独立 span；并行子任务继承父标识，不共享可变栈。"""
    parent = span_id()
    token = _current.set((trace_id() or uuid4().hex, uuid4().hex[:16]))
    started = perf_counter()
    try:
        yield fields
    except BaseException as exc:
        from videomind.workflow.coverage import AwaitVideo

        if isinstance(exc, AwaitVideo):
            fields.update(status="waiting", task_id=getattr(exc.row, "task_id", None))
            fields.pop("error", None)
        else:
            fields.update(status="error", error=type(exc).__name__)
        raise
    finally:
        try:
            fields.setdefault("elapsed_ms", round((perf_counter() - started) * 1000, 2))
            if (
                isinstance(fields.get("http_status"), int)
                and fields["http_status"] >= 400
            ):
                fields["status"] = "error"
            fields.setdefault("status", "ok")
            meta = {"event": event, "parent_span_id": parent}
            for key in _fields.intersection(fields):
                val = fields[key]
                if isinstance(val, UUID):
                    val = str(val)
                if type(val) in (int, float, bool, str):
                    meta[key] = val
            level = logging.WARNING if fields["status"] == "error" else logging.INFO
            if _log.hasHandlers():
                _log.log(level, event, extra={"vm_event": meta})
        finally:
            _current.reset(token)
