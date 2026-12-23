"""显式记忆命令及文本呈现。"""
import re
from pathlib import Path

from videomind.memory.learning import progress_text


def command(memory, line, *, encoder=None):
    op, _, value = line.strip().partition(" ")
    value = value.strip()
    if op == "/history":
        return "\n\n".join(f"问：{q}\n答：{a}" for q, a in reversed(memory.rows(10))) or "暂无历史问答"
    if op == "/recap":
        hits = memory.recall(value, encoder, limit=6)
        ordered = hits if value else reversed(hits)
        return "\n".join(f"#{i}  {q} → {a}" for i, q, a in ordered) or "暂无匹配的早期摘要，最近两轮可用 /history 查看。"
    if op == "/forget-turn":
        if not re.fullmatch(r"[0-9]{1,18}", value):
            return "用法：/forget-turn 轮次编号"
        if not memory.db.delete_turn(int(value)):
            return "当前会话中没有这条记录"

        memory.last_evidence = memory.answer_evidence = ""
        return "已删除该轮问答和检索记录，学习状态与偏好保持不变"
    if op == "/turn":
        if not re.fullmatch(r"[0-9]{1,18}", value):
            return "用法：/turn 轮次编号"
        row = memory.db.turn(int(value))
        if not row:
            return "当前会话中没有这条记录"
        status = f"此回答已在 #{row[2]} 被质疑，已退出自动召回。\n" if row[2] else ""
        return status + f"问：{row[0]}\n答：{row[1]}"
    if op in ("/profile", "/unprofile"):
        if not memory.scope[1]:
            return "请用 --session 指定会话名，相同会话名可共用跨视频偏好。"
        if op == "/profile" and not value:
            return memory.profile() or "暂无跨视频偏好"
        if len(value) > 400:
            return "跨视频偏好最多 400 字"
        memory.db.set_profile(None if op == "/unprofile" else value)
        if op == "/unprofile":
            return "已删除同名会话的跨视频偏好"
        return "已更新同名会话的跨视频偏好"
    if op == "/evidence":
        return memory.last_evidence or "当前进程还没有概述证据，请先提问“概括视频内容”。"
    if op == "/memory":
        return memory.learning()
    if op == "/state":
        state = memory.study()
        lines = []
        if progress := progress_text(state):
            lines.append(progress)
        if chapter := state.get("chapter"):
            lines.append(f"最近查看　第 {chapter['number']} 章  {chapter['title']}")
        if "summary" in state:
            lines.append("最近概括　" + state["summary"])
        if demo := state.get("demo"):
            lines.append("最近演示　" + demo["title"])
            if "values" in demo:
                lines.append(f"数组 {demo['values']}　目标值 {demo['goal']}")
            path = Path("outputs/demos") / demo["file"]
            lines.append(str(path.resolve()) + ("" if path.is_file() else "（文件已移走）"))
        return "\n".join(lines) or "暂无学习状态"
    if op == "/remember":
        if not 1 <= len(value) <= 400:
            return "用法：/remember 学习备注（最多 400 字，覆盖原备注）"
        memory.db.set_note(value)
        return "已更新本会话的学习备注"
    if line.strip() in ("/clear", "/forget"):
        memory.forget(clear=op == "/clear")
        if op == "/clear":
            return "已清除本会话的问答、学习状态、断点和备注"
        return "已清除本视频的学习备注、自动偏好和学习进度"
    return ("可用命令：/progress 处理进度，/range 起点 终点 指定范围，/all 处理全片，"
            "/chapters 章节目录，/chapter N 单章摘要，/demo [主题] 生成演示，/state 学习状态，"
            "/evidence 查看依据，/history 近期问答，/recap [关键词] 早期摘要，/turn N 查看原问答，/forget-turn N 删除单轮，"
            "/memory /remember 内容 /forget /profile [跨视频偏好] /unprofile /clear /exit")
