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
    Command("/help", "查看全部命令"),
    Command("/videos", "查看当前会话的视频"),
    Command("/switch", "切换视频", "编号或标题"),
    Command("/resume", "继续上次学习"),
    Command("/summary", "概括视频内容"),
    Command("/chapters", "查看章节目录"),
    Command("/chapter", "概括指定章节", "章号"),
    Command("/chat", "普通聊天", "问题"),
    Command("/demo", "生成交互演示", "[主题]"),
    Command("/memory", "查看学习记忆"),
    Command("/history", "查看近期问答"),
    Command("/progress", "查看处理进度"),
    Command("/range", "指定视频范围", "起点 终点"),
    Command("/all", "处理全片"),
    Command("/state", "查看学习状态"),
    Command("/evidence", "查看上次回答的依据"),
    Command("/recap", "回顾早期问答", "[关键词]"),
    Command("/turn", "查看一轮原文", "轮次编号"),
    Command("/remember", "更新学习备注", "内容"),
    Command("/profile", "查看或设置跨视频偏好", "[偏好]"),
    Command("/unprofile", "删除跨视频偏好", destructive=True),
    Command("/forget", "清除本视频备注、偏好和进度", destructive=True),
    Command("/forget-turn", "删除一轮问答", "轮次编号", destructive=True),
    Command("/clear", "清空本视频会话", destructive=True),
    Command("/exit", "退出程序"),
)
BY_NAME = {cmd.name: cmd for cmd in COMMANDS}


def help_text():
    return "可用命令：\n" + "\n".join(
        f"  {cmd.name:<14} {cmd.description}" + (f"  {cmd.args}" if cmd.args else "") for cmd in COMMANDS
    )


def expand_shortcut(question):
    if question is not None and question.strip() == "/summary":
        return "概括视频内容"
    return question
