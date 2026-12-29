"""单个 Web 进程的用户准入控制。仅限制昂贵操作，不拦截查询进度和取消。"""

from collections import Counter, OrderedDict, deque
from contextlib import contextmanager
from math import ceil
from threading import Lock
from time import monotonic

from videomind.config import setting

from .exceptions import ServiceError


class Admission:
    def __init__(self):
        self.lock = Lock()
        self.active = Counter()
        self.recent = OrderedDict()

    @contextmanager
    def request(self, user, kind):
        key = (user, kind)
        concurrency = setting(f"USER_{kind}_CONCURRENCY", 2, 1)
        rate = setting(f"USER_{kind}_RPM", 30 if kind == "CHAT" else 12, 1)
        with self.lock:
            now = monotonic()
            while self.recent and next(iter(self.recent.values()))[-1] <= now - 60:
                self.recent.popitem(last=False)
            if self.active[key] >= concurrency:
                raise ServiceError(
                    429,
                    "当前账户有过多并发请求，请稍后再试",
                    headers={"Retry-After": "1"},
                )
            window = self.recent.setdefault(key, deque())
            while window and window[0] <= now - 60:
                window.popleft()
            if len(window) >= rate:
                raise ServiceError(
                    429,
                    "请求过于频繁，请稍后再试",
                    headers={"Retry-After": str(max(1, ceil(window[0] + 60 - now)))},
                )
            window.append(now)
            self.recent.move_to_end(key)
            self.active[key] += 1
        try:
            yield
        finally:
            with self.lock:
                self.active[key] -= 1
                if not self.active[key]:
                    del self.active[key]
