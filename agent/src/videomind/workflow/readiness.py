"""视频任务是否已可查询。解析中的问题由上层转成待答请求。"""


class AwaitVideo(Exception):
    def __init__(self, row):
        self.row = row
        super().__init__("视频资料尚未就绪")


def require_ready(row):
    if row.status == "READY":
        return
    if row.status in ("FAILED", "CANCELLED"):
        detail = getattr(row, "error_message", None)
        reason = f"：{detail[:120]}" if detail else ""
        raise ValueError(f"任务已结束且未生成资料{reason}。请重新提交视频。")
    raise AwaitVideo(row)
