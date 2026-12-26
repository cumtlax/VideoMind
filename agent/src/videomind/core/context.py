"""按每次请求估算输入 token，保留当前问题与工具协议。"""
import json
import math
import re
import sys
from functools import lru_cache

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

DEFAULT_LIMIT = 128000
IMAGE_COST = 1024


class ContextLimitError(ValueError):
    """必要信息超出单次输入预算。"""


@lru_cache(maxsize=1)
def encoding():
    try:
        return tiktoken.get_encoding("o200k_base")
    except (OSError, ValueError):
        print("分词表不可用，按 UTF-8 字节数保守估计输入。", file=sys.stderr)
        return None


def tokens(text):
    codec = encoding()
    return len(codec.encode_ordinary(text)) if codec else len(text.encode("utf-8"))


def serialized(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def schema_cost(tools):
    return tokens(serialized([convert_to_openai_tool(t) for t in tools])) if tools else 0


def message_cost(message):
    cost = 8
    if isinstance(message.content, str):
        cost += tokens(message.content)
    else:
        for part in message.content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                cost += IMAGE_COST
            else:
                cost += tokens(serialized(part))
    if isinstance(message, AIMessage) and message.tool_calls:
        cost += tokens(serialized(message.tool_calls))
    if isinstance(message, ToolMessage):
        cost += tokens(message.tool_call_id)
    return cost


class ContextBudget:
    """同一会话共享服务端用量反馈，留出消息封装和分词差异余量。"""
    def __init__(self, limit=DEFAULT_LIMIT, trace=False):
        self.limit = limit
        self.trace = trace
        self.scale = 1.35

    @property
    def available(self):
        return int(self.limit / self.scale)

    def prepare(self, messages, schema):
        fitted, initial, total = fit(messages, self.available, schema)
        if self.trace:
            print(f"输入估算 {math.ceil(total*self.scale)}/{self.limit} tokens · "
                  f"工具定义 {schema} · 压缩节省 {initial-total} · 余量系数 {self.scale:.2f}",
                  file=sys.stderr)
        return fitted, total

    def observe(self, estimated, actual):
        if estimated >= 128 and actual > 0:
            self.scale = max(self.scale, min(3.0, actual / estimated * 1.05))


def fit(messages, limit, schema=0):
    """只修改请求副本。历史按问答对删除，旧工具轮连同截图一起收缩。"""
    rows = list(messages)
    costs = [message_cost(m) for m in rows]
    total = initial = sum(costs) + schema + 4

    def replace(i, message=None):
        nonlocal total
        cost = message_cost(message) if message is not None else 0
        total += cost - costs[i]
        rows[i], costs[i] = message, cost

    # 只有 Memory.context 生成的消息可按历史淘汰，不能误删真实问题、审查材料或概括批次。
    pairs = {}
    background = []
    for i, msg in enumerate(rows):
        match = re.fullmatch(r"vm-[qa]-(\d+)", msg.id or "")
        if match:
            pairs.setdefault(int(match[1]), []).append(i)
        elif msg.id in ("vm-note", "vm-summary", "vm-demo", "vm-chapter", "vm-progress",
                        "vm-profile", "vm-preferences") or (msg.id or "").startswith("vm-recap-"):
            background.append(i)
    # 相同原文在多轮工具回包中重复时保留最后一次。保留所有工具 ID，避免破坏协议。
    if total > limit:
        seen = set()
        for i in reversed(range(len(rows))):
            msg = rows[i]
            if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
                continue
            kept = []
            for line in msg.content.splitlines():
                if re.match(r"^\[S\d+(?:-\d+)* ", line):
                    if line in seen:
                        continue
                    seen.add(line)
                kept.append(line)
            content = "\n".join(kept) or "重复字幕见后续工具结果。"
            if len(content) < len(msg.content):
                replace(i, msg.model_copy(update={"content": content}))
    # 优先移除低相关度召回记录，再裁剪近期问答。保留原始工具协议。
    for i in background:
        if total > limit and (rows[i].id or "").startswith("vm-recap-"):
            replace(i)
    rounds = [i for i, msg in enumerate(rows) if isinstance(msg, AIMessage) and msg.tool_calls]
    for n in sorted(pairs, reverse=True):
        if total <= limit:
            break
        if n >= 2:
            for i in pairs[n]:
                replace(i)
    for i in reversed(background):
        if total > limit and rows[i] is not None and ((rows[i].id or "").startswith("vm-recap-") or rows[i].id == "vm-summary"):
            replace(i)
    for start, end in zip(rounds, rounds[1:]):
        if total <= limit:
            break
        # 把完整的旧调用及所有回包替换为非证据提示，保留可交付的结果编号。
        handles = []
        for i in range(start + 1, end):
            if isinstance(rows[i], ToolMessage):
                match = re.match(r"^\[R\d+\]\n[^\n]+", rows[i].content)
                if match:
                    handles.append(match[0][:160])
                replace(i)
            elif isinstance(rows[i], HumanMessage) and isinstance(rows[i].content, list):
                replace(i)
        names = "、".join(call["name"] for call in rows[start].tool_calls)
        replace(start, HumanMessage(content=f"较早工具记录已压缩（仅作提示）：{names}\n" + "\n".join(handles)))
    if total > limit:
        for i in pairs.get(1, []):
            replace(i)
    # 最新回包仍过长时只裁掉完整字幕行，保留工具 ID、完整数字和原始引文。
    for i, msg in enumerate(rows):
        if total <= limit:
            break
        if not isinstance(msg, (ToolMessage, HumanMessage)) or not isinstance(msg.content, str):
            continue
        if isinstance(msg, HumanMessage) and msg.id != "vm-retrieval":
            continue
        lines = msg.content.splitlines()
        while total > limit and sum(line.startswith("[S") for line in lines) > 1:
            lines.pop()
            replace(i, msg.model_copy(update={"content": "\n".join(lines) + "\n部分字幕已省略。"}))
    # 在删除最近一轮指代信息前先尝试释放低优先级背景。
    for kind in ("vm-profile", "vm-progress", "vm-preferences", "vm-note", "vm-chapter", "vm-demo"):
        if total <= limit:
            break
        for i in background:
            if rows[i] is not None and rows[i].id == kind:
                replace(i)
    if total > limit:
        for i in pairs.get(0, []):
            replace(i)
    if total > limit:
        raise ContextLimitError(f"必要输入约 {total} tokens，预留余量后可用 {limit}。"
                                "请缩短问题或减少截图，或在模型支持范围内提高 --context-tokens。")
    return [m for m in rows if m is not None], initial, total
