"""可选的单轮事件记录。各评测线程独立，日常问答不保存额外内容。"""

import logging
import os
import subprocess
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import RLock
from time import perf_counter

from filelock import Timeout
from openai import OpenAIError

from videomind.runtime.observability import span, span_id, trace_id

_current = ContextVar("videomind_events", default=None)


_item = ContextVar("item_number", default=None)
_tool_id = ContextVar("tool_id", default=None)


@contextmanager
def item_scope(number):
    token = _item.set(number)
    try:
        yield
    finally:
        _item.reset(token)


_progress = ContextVar("videomind_progress", default=None)


@contextmanager
def observe_progress(emit):
    """只发执行阶段与工具名，不对外转发评测日志中的输入、草稿和资料。"""
    token = _progress.set(emit)
    try:
        yield
    finally:
        _progress.reset(token)


def report(stage, **public_fields):
    emit = _progress.get()
    if emit is not None:
        if _item.get() is not None:
            public_fields["item"] = _item.get()
        emit({"stage": stage, **public_fields})


@contextmanager
def record_steps(steps):
    """同一组结构化事件用于实时显示和历史回放。"""
    forward = _progress.get()
    started = perf_counter()

    lock = RLock()

    def record(item):
        with lock:
            append(item)

    def append(item):
        step = {**item, "at_ms": round((perf_counter() - started) * 1000)}
        if step["stage"] == "summary" and steps and steps[-1]["stage"] == "summary":
            steps[-1] = step
        else:
            steps.append(step)
        if forward:
            forward(step)

    with observe_progress(record):
        yield


@contextmanager
def tool_progress(call_id, name, action, ctx):
    """仅在工具真正执行后计数。调用标识由服务端分配。"""
    from videomind.workflow.coverage import AwaitVideo

    fields = {"call_id": call_id, "tool": name, "action": action}
    report("tool", **fields)
    started = perf_counter()
    before = len(ctx.seen)
    status = "failed"
    try:
        yield
        status = "done"
    except AwaitVideo:
        status = "waiting"
        raise
    except Exception as exc:
        from videomind.context.session import VideoNotice
        from videomind.generation.overview import SummaryValidationError

        if isinstance(exc, VideoNotice):
            fields["reason"] = str(exc)
        elif isinstance(exc, SummaryValidationError):
            fields["reason"] = "总结未通过原文核验，未发布草稿。"
        elif action == "summary":
            fields["reason"] = f"生成总结时出错（{type(exc).__name__}）。"
        elif name == "create_visualization":
            fields["reason"] = "演示参数或依据未通过检查。"
        elif name == "get_frames":
            if isinstance(exc, Timeout):
                fields["reason"] = "等待画面缓存超时，请稍后重试。"
            elif isinstance(exc, OpenAIError):
                from videomind.runtime.model import service_error

                fields["reason"] = service_error(exc, "视觉模型")
            elif isinstance(exc, subprocess.TimeoutExpired):
                fields["reason"] = "读取视频画面超时。"
            else:
                fields["reason"] = f"画面提取或识别失败（{type(exc).__name__}）。"
        raise
    finally:
        if name == "get_frames":
            fields.update(
                frames_left=ctx.frames_left,
                sampled_ms=[
                    ctx.refs[k]["start_ms"]
                    for k in list(ctx.seen)[before:]
                    if k in ctx.refs and ctx.refs[k]["type"] in {"FRAME", "OCR"}
                ],
            )
            if any(ctx.refs[k]["type"] == "OCR" for k in list(ctx.seen)[before:] if k in ctx.refs):
                fields["reason"] = "部分画面仅取得 OCR 文字，无法核实这些画面的动作或外观。"
        report(
            "tool_end",
            **fields,
            status=status,
            duration_ms=round((perf_counter() - started) * 1000),
            count=len(ctx.seen) - before,
        )


def trace_sink(trace):
    """兼容旧的 trace=True 调用。新入口可传入自己的诊断回调。"""
    if trace is True:
        return lambda *parts: logging.getLogger(__name__).warning(" ".join(map(str, parts)))
    return trace or None


@contextmanager
def capture():
    events = []
    token = _current.set(events)
    try:
        yield events
    finally:
        _current.reset(token)


@contextmanager
def measure(kind, **fields):
    events = _current.get()
    traced = bool(trace_id())
    legacy = not traced and kind in {"model", "vision", "asr", "embedding", "rerank", "vad"} and os.getenv("VIDEOMIND_MODEL_METRICS") == "1"
    if events is None and not (traced or legacy):
        yield None
        return
    token = _tool_id.set(fields.get("call_id")) if kind == "tool" else None
    item = {"kind": kind, "item": _item.get(), **fields}
    with span(kind) if traced else nullcontext(None) as log:
        if log is not None:
            item.update(trace_id=trace_id(), span_id=span_id())
        if events is not None:
            events.append(item)
        start = perf_counter()
        try:
            yield item
            item["status"] = "ok"
        except Exception as exc:
            if isinstance(getattr(exc,"status_code",None),int):
                item["http_status"]=exc.status_code
            item.update(status="error", error=type(exc).__name__)
            raise
        finally:
            if token is not None:
                _tool_id.reset(token)
            item["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
            if log is not None:
                log.update(item)
            elif legacy:
                logging.getLogger("videomind.metrics").info(
                    "kind=%s role=%s status=%s http=%s elapsed_ms=%s queue_ms=%s input=%s output=%s",
                    kind, item.get("role", item.get("stage","-")), item["status"],
                    item.get("http_status","-"), item["elapsed_ms"], item.get("queue_ms","-"),
                    item.get("input_tokens","-"), item.get("output_tokens","-"),
                )


def retrieval(video_id, query, start, end, segment_type, rows, result):
    events = _current.get()
    if events is None:
        return
    ranks = result.ranks if result else {}
    candidates = {sid for ids in ranks.values() for sid in ids}
    spans = {str(sid): [a, b] for sid, _, a, b, _ in rows if sid in candidates}
    hits = result.hits if result else rows[:40]
    tool_id = _tool_id.get()
    events.append(
        {
            "kind": "retrieval",
            "call_id": tool_id,
            "video_id": str(video_id),
            "query": query,
            "start_ms": start,
            "end_ms": end,
            "segment_type": segment_type,
            "mode": result.status if result else "range",
            "ranks": {k: list(map(str, v)) for k, v in ranks.items()},
            "candidate_windows": spans,
            "hits": [
                {"segment_id": str(sid), "type": typ, "start_ms": a, "end_ms": b, "text": text[:1200]}
                for sid, typ, a, b, text in hits
            ],
        }
    )
