"""在字符与 token 双预算下选取可供当前问题参考的历史。"""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage

from videomind.core.context import message_cost
from videomind.memory.learning import (
    clip,
    history_question,
    progress_text,
    signals,
    usable,
)
from videomind.memory.policy import intent, referenced_item
from videomind.rag.tokenization import normalize


def build_history(memory, question, budget=3000, encoder=None, *, token_budget=None):
    """先为追问保留最近对话和定位状态，再召回旧摘录。字符和 token 两项上限同时生效。"""
    if budget <= 0 or (token_budget is not None and token_budget <= 0):
        return []
    messages, chosen = [], []
    remaining = token_budget
    state = memory.study()
    current = signals(question)
    state.update(current.update(state))
    query = current.question or question
    plan = intent(query)
    disputed = memory.correction_target(question)
    raw = memory.db.recent()
    rows = []
    for turn, q, a in raw:
        if len(rows) >= (6 if plan.ordinal else 2):
            break
        if disputed and turn == disputed[0]:
            continue
        cleaned = history_question(q)
        body = usable(a)
        if cleaned and body and (cleaned, body) not in rows:
            rows.append((cleaned, body))

    def reserve(group):
        nonlocal budget, remaining
        length = sum(len(m.content) for m in group)
        if length > budget:
            return False
        if remaining is not None:
            cost = sum(message_cost(m) for m in group)
            if cost > remaining:
                return False
            remaining -= cost
        budget -= length
        return True

    def add(name, text):
        msg = HumanMessage(content=text, id="vm-" + name)
        if reserve([msg]):
            messages.append(msg)
            return True
        return False

    def pair(i, size, focus_text=None):
        q, a = rows[i]
        a = focus_text or a
        size = min(budget, size)
        while size >= 48:
            prompt = clip(q, size // 2)
            reply = clip(a or "无正文", size - len(prompt))
            group = [HumanMessage(content=prompt, id=f"vm-q-{i}"), AIMessage(content=reply, id=f"vm-a-{i}")]
            if reserve(group):
                chosen.append((i, group))
                return
            size //= 2

    # 指代上一章或上次演示时，结构化状态不截断，避免半个数组被当成完整输入。
    fields = []
    if chapter := state.get("chapter"):
        fields.append(("chapter", "最近查看的章节（秒，仅供定位）" + json.dumps(chapter, ensure_ascii=False)))
    if demo := state.get("demo"):
        values = {k: v for k, v in demo.items() if k != "file"}
        fields.append(("demo", "上次交付的演示（仅供追问）" + json.dumps(values, ensure_ascii=False)))
    focus = (
        "demo"
        if re.search(r"演示|数组|目标|指针|demo", query, re.I)
        else "chapter"
        if re.search(r"章|上节|这一节|chapter", query, re.I)
        else ""
    )
    for name, content in fields:
        if name == focus:
            add(name, content)
    if disputed:
        add("recap-disputed", "用户正在质疑上次的回答，请重新核对视频。原问题：" + clip(disputed[1], 180))
    # 序号指代优先保留对应段落，防止固定的前缀裁剪丢失第二种方案。
    reference = None
    if plan.ordinal:
        for i, (_, body) in enumerate(rows[:6]):
            if item := referenced_item(body, plan.ordinal):
                reference = i
                pair(i, min(900, max(100, budget // 2)), item)
                break
    progress = progress_text(state, query)
    if plan.kind == "progress" and progress:
        pending = [
            item["topic"]
            for item in reversed(list(state.get("progress", {}).values()))
            if item["status"] == "待复习"
        ]
        if pending and re.search("没|不懂|待复习|薄弱", query):
            progress = "待复习 " + "、".join(pending)
        add("progress", "学习进度（用户自述）：" + clip(progress, min(600, budget // 2)))
    if note := memory.note():
        add("note", "手动学习备注（仅供理解偏好）：" + note)
    if preferences := state.get("preferences"):
        add("preferences", "用户明确的表达偏好：" + json.dumps(preferences, ensure_ascii=False))
    if rows and reference != 0:
        pair(0, min(1200 if plan.kind == "follow" else 900, max(100, budget // 2)))
    if profile := memory.profile():
        add("profile", "通用学习偏好：" + profile)
    for name, content in fields:
        if name != focus:
            add(name, content)
    if progress and plan.kind != "progress":
        add("progress", "学习进度（用户自述）：" + clip(progress, 240))
    included = set()
    recent = {normalize(clip(" ".join(q.split()), 100)) for q, _ in rows[:2]}
    if reference is not None:
        recent.add(normalize(clip(" ".join(rows[reference][0].split()), 100)))

    def add_recap(row):
        turn, q, a = row
        key = normalize(q)
        if key in recent or (disputed and turn == disputed[0]):
            return
        if key not in included and len(included) < plan.limit:
            if add(f"recap-{turn}", "早期问答摘录（仅作背景）" + q + " → " + a):
                included.add(key)

    # 最近一轮保留指代。若旧问题高度匹配，先为它保留一个位置，避免被无关近邻挤掉。
    recap = []
    if budget >= 48 and len(raw) > 2:
        recap = memory.recall(query, encoder, limit=plan.limit + 2)
        if recap:
            add_recap(recap[0])
    if len(rows) > 1 and reference != 1:
        pair(1, min(900, max(100, budget // 2)))
    summary = state.get("summary")
    if summary and not disputed and not any(summary in a for _, a in rows[:2]):
        add("summary", "之前的全片概括（仅作背景）" + summary)

    # 已归档的早期内容可跨越最近 102 轮。继续学习时，额外提供去重的近期主题回顾。
    if plan.kind == "review" or (len(raw) >= 8 and re.search(r"继续|接着", query)):
        recap += memory.recall("", None, limit=plan.limit + 2)
    for row in recap:
        add_recap(row)

    for _, group in sorted(chosen, reverse=True):
        messages.extend(group)
    return messages
