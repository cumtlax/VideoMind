"""提问阶段的命令目录，供终端菜单和纯文本帮助共用。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    name: str
    description: str
    args: str = ""
    destructive: bool = False

    @property
    def requires_args(self):
        return bool(self.args) and not self.args.startswith("[")


COMMANDS = (
    Command("/help", "查看帮助"),
    Command("/videos", "查看视频列表"),
    Command("/progress", "当前视频解析进度"),
    Command("/history", "近期问答", "[页码]"),
    Command("/cache", "查看缓存或预览清理", "[编号 | expired | clean 编号] [--apply]"),
    Command("/compact", "按视频范围压缩当前会话的早期问答"),
    Command("/clear", "二次确认清空本会话记忆", destructive=True),
    Command("/exit", "退出"),
)
