"""在字符与 token 双预算下选取可供当前问题参考的历史。"""
import json
import re

from langchain_core.messages import AIMessage, HumanMessage

from videomind.core.context import message_cost
from videomind.memory.learning import (
    clip,
    excerpt,
    failed,
    for_model,
    history_question,
    progress_text,
    signals,
)
from videomind.rag.tokenization import keywords, normalize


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
    raw = memory.db.recent()
    rows = []
    for _, q, a in raw:
        cleaned = history_question(q)
        body = for_model(a)
        if cleaned and not failed(body):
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

    def pair(i, size):
        q, a = rows[i]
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
    focus = ("demo" if re.search(r"演示|数组|目标|指针|demo", query, re.I) else
             "chapter" if re.search(r"章|上节|这一节|chapter", query, re.I) else "")
    for name, content in fields:
        if name == focus:
            add(name, content)
    if note := memory.note():
        add("note", "手动学习备注（仅供理解偏好）：" + note)
    if preferences := state.get("preferences"):
        add("preferences", "用户明确的表达偏好：" + json.dumps(preferences, ensure_ascii=False))
    if rows:
        pair(0, min(900, max(100, budget // 2)))
    if profile := memory.profile():
        add("profile", "通用学习偏好：" + profile)
    for name, content in fields:
        if name != focus:
            add(name, content)
    if progress := progress_text(state):
        add("progress", "学习进度（用户自述）：" + clip(progress, 240))
    included = set()

    def add_recap(row):
        turn, q, a = row
        if any(q == clip(" ".join(item[0].split()), 100) for item in rows[:2]):
            return
        if q not in included and len(included) < 3:
            if add(f"recap-{turn}", "早期问答摘录（仅作背景）" + q + " → " + a):
                included.add(q)

    # 最近一轮保留指代。若旧问题高度匹配，先为它保留一个位置，避免被无关近邻挤掉。
    recap = []
    if budget >= 48 and len(raw) > 2:
        recap = memory.recall(query, encoder)
        if recap:
            add_recap(recap[0])
    if len(rows) > 1:
        pair(1, min(900, max(100, budget // 2)))
    summary = state.get("summary")
    if summary and not any(summary in a for _, a in rows[:2]):
        add("summary", "之前的全片概括（仅作背景）" + summary)

    # 已归档的早期内容可跨越最近 102 轮。继续学习时，额外提供去重的近期主题回顾。
    if len(raw) >= 8 and re.search(r"继续|接着|复习|学过|回顾|上次|之前", query):
        recap += memory.archive.find(limit=6)
    for row in recap:
        add_recap(row)

    # 摘录不一定包含本轮关心的细节。从最近 100 条旧回答里补找匹配原句。
    if len(included) < 3 and budget >= 48 and (keys := keywords(normalize(query))):
        matches = []
        for turn, q, a in raw[2:]:
            prompt = clip(" ".join(history_question(q).split()), 100)
            if not prompt or prompt in included:
                continue
            body = for_model(a)[:6000]
            if failed(body) or "已生成交互演示" in body:
                continue
            score = len(keys & keywords(normalize(body)))
            if score:
                matches.append((score, turn, prompt, body))
        for _, turn, prompt, body in sorted(matches, reverse=True):
            add_recap((turn, prompt, clip(excerpt(body, keys), 160)))
            if len(included) == 3:
                break

    for _, group in sorted(chosen, reverse=True):
        messages.extend(group)
    return messages
