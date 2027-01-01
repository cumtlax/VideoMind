"""本机多个 API / Worker 进程共享模型并发配额，不在等待期间占用数据库连接。"""

import logging
from concurrent.futures import Future
from contextlib import contextmanager
from functools import lru_cache
from itertools import count
from threading import Lock
from time import monotonic, sleep

from filelock import Timeout

from videomind.config import setting
from videomind.storage import cache

LOG = logging.getLogger(__name__)
_LIMITS = {
    "LLM": ("LLM_CONCURRENCY", 8),
    "ASR": ("ASR_GLOBAL_CONCURRENCY", 4),
    "RETRIEVAL": ("RETRIEVAL_CONCURRENCY", 6),
    "VISION": ("VISION_CONCURRENCY", 6),
}
_gates = {k: Lock() for k in _LIMITS}
_offsets = {k: count() for k in _LIMITS}


def turn_cache(func):
    """同轮相同只读请求共享进行中的结果。不同请求并行，异常不进入缓存。"""
    cached = lru_cache(maxsize=24)(func)
    active = {}
    lock = Lock()

    def invalidate():
        nonlocal cached
        # 整体换代，旧的在途请求仍可交付，不能覆盖新帧入库后的查询结果。
        with lock:
            cached = lru_cache(maxsize=24)(func)

    def lookup(*args):
        with lock:
            current = cached
            key = (current, args)
            job = active.get(key)
            if job is None:
                active[key] = job = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return job.result()
        try:
            value = current(*args)
            job.set_result(value)
            return value
        except BaseException as exc:
            job.set_exception(exc)
            raise
        finally:
            with lock:
                del active[key]

    lookup.cache_clear = invalidate
    return lookup


class CapacityTimeout(RuntimeError):
    pass


def _acquire(group, deadline):
    # 每进程每一类只有一位等候者探测文件锁，避免并发轮询。进程退出由 OS 收回锁。
    key, default = _LIMITS[group]
    size = min(32, setting(key, default, 1))
    gate = _gates[group]
    if not gate.acquire(timeout=max(0, deadline - monotonic())):
        return None
    try:
        base = next(_offsets[group])
        locks = {}
        while monotonic() < deadline:
            for i in range(size):
                if i not in locks:
                    locks[i] = cache.lock(
                        f"capacity-{group}-{(base + i) % size}", timeout=0
                    )
                try:
                    locks[i].acquire()
                    return locks[i]
                except Timeout:
                    continue
            sleep(0.015)
        return None
    finally:
        gate.release()


@contextmanager
def slot(role, event=None):
    group = "VISION" if role in {"VLM", "OCR"} else role
    start = monotonic()
    lock = _acquire(group, start + setting("MODEL_WAIT_SECONDS", 15, 1))
    wait = round((monotonic() - start) * 1000, 2)
    if event is not None:
        event["queue_ms"] = wait
    if lock is None:
        LOG.warning("模型容量等待超时 role=%s wait_ms=%s", role, wait)
        raise CapacityTimeout(f"{role} 请求繁忙，请稍后再试")
    try:
        yield
    finally:
        lock.release()
