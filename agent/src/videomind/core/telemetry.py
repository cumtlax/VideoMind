"""可选的单轮事件记录。各评测线程独立，日常问答不保存额外内容。"""

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

_current = ContextVar("videomind_events", default=None)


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
    if events is None:
        yield None
        return
    item = {"kind": kind, **fields}
    events.append(item)
    start = perf_counter()
    try:
        yield item
        item["status"] = "ok"
    except Exception as exc:
        item.update(status="error", error=type(exc).__name__)
        raise
    finally:
        item["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)


def retrieval(video_id, query, start, end, segment_type, rows, result):
    events = _current.get()
    if events is None:
        return
    ranks = result.ranks if result else {}
    candidates = {sid for ids in ranks.values() for sid in ids}
    spans = {str(sid): [a, b] for sid, _, a, b, _ in rows if sid in candidates}
    hits = result.hits if result else rows[:40]
    tool_id = next((r["call_id"] for r in reversed(events) if r["kind"] == "tool"), None)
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
