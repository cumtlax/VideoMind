import base64
import subprocess

from langchain_core.tools import tool

from videomind.tools.state import ToolContext
from videomind.video.media import extract, stamp
from videomind.video.online import OnlineVideo


def make_tool(ctx: ToolContext):
    @tool
    def get_frames(timestamps: list[float]) -> str:
        """按秒数列表查看视频截图，每个问题最多抽取四帧。"""
        notes = []
        times = list(dict.fromkeys(timestamps))[: ctx.budget.frames]
        if ctx.region and any(not ctx.region[0] <= t < ctx.region[1] for t in times):
            return "截图超出用户选择的时间范围。"
        if ctx.coverage and not ctx.region and any(t > ctx.cues[-1].end for t in times):
            return "该时间尚未处理，请指定 /range。"
        online = None
        if isinstance(ctx.video, OnlineVideo):
            try:
                online = ctx.video.frames(times)
            except (ValueError, OSError, subprocess.TimeoutExpired):
                return "在线视频画面获取失败，请稍后重试或仅依据字幕回答。"
        for t in times:
            if ctx.budget.frames <= 0:
                notes.append("本次抽帧额度已用完")
                break
            ctx.budget.frames -= 1
            try:
                jpeg = online[t] if online is not None else extract(ctx.video, t)
            except (ValueError, OSError, KeyError, subprocess.TimeoutExpired):
                notes.append(f"{t} 秒抽帧失败，请检查 FFmpeg 和视频时长")
                continue
            key = f"F{4 - ctx.budget.frames}"
            ctx.seen[key] = t
            label = f"{key} 采样位置 {stamp(t)}"
            notes.append(label)
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            ctx.pictures[key] = [
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": {"url": url}},
            ]
            ctx.images.extend(ctx.pictures[key])
        return "\n".join(notes) or "未指定时间"

    return get_frames
