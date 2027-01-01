"""覆盖按已提交区间判断。时间单位统一为原片毫秒。"""


class AwaitVideo(Exception):
    def __init__(self, row, mode, start=None, end=None):
        self.row = row
        self.spec = {"mode": mode, "start": start, "end": end}
        super().__init__("视频资料尚未覆盖")


def covered(intervals, start, end):
    cursor = start
    for a, b in sorted(intervals):
        if a > cursor:
            break
        cursor = max(cursor, b)
        if cursor >= end:
            return True
    return False


def require(row, mode, start=None, end=None):
    if mode == "range":
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= 360000000:
            raise ValueError("指定的时间区间无效")
        if row.duration_ms and start >= row.duration_ms:
            raise ValueError("指定的起点超出了视频时长")
        if covered(row.coverage, start, min(end, row.duration_ms or end)):
            return
    elif mode == "full":
        if (
            row.status == "READY"
            and row.coverage
            and (not row.duration_ms or covered(row.coverage, 0, row.duration_ms))
        ):
            return
    elif mode == "any":
        if row.coverage:
            return
    else:
        raise ValueError("未知覆盖方式")
    if row.status in ("FAILED", "CANCELLED", "READY"):
        detail = getattr(row, "error_message", None)
        reason = f"：{detail[:120]}" if detail else ""
        raise ValueError(f"任务已结束且未覆盖所需资料{reason}。请重新提交视频或调整区间。")
    raise AwaitVideo(row, mode, start, end)


def require_all(requests, check=require):
    """先检查全部目标。任何目标永久失败时不再等待其他目标。"""
    waiting = None
    for row, spec in requests:
        try:
            check(row, **spec)
        except AwaitVideo as exc:
            waiting = waiting or exc
    if waiting:
        raise waiting
