"""按每次请求估算输入 token，保留当前问题与工具协议。"""

import itertools
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from videomind.config import setting
from videomind.runtime.telemetry import trace_sink

DEFAULT_LIMIT = 128000


class ContextLimitError(ValueError):
    """必要信息超出单次输入预算。"""


@lru_cache(maxsize=1)
def encoding():
    try:
        return tiktoken.get_encoding("o200k_base")
    except (OSError, ValueError):
        logging.getLogger(__name__).warning("分词表不可用，按 UTF-8 字节数保守估计输入。")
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
        cost += sum(tokens(serialized(part)) for part in message.content)
    if isinstance(message, AIMessage) and message.tool_calls:
        cost += tokens(serialized(message.tool_calls))
    if isinstance(message, ToolMessage):
        cost += tokens(message.tool_call_id)
    return cost


class ContextBudget:
    """同一会话共享服务端用量反馈，留出消息封装和分词差异余量。"""

    def __init__(self, limit=DEFAULT_LIMIT, trace=None):
        self.limit = limit
        self.trace = trace_sink(trace)
        self.scale = 1.35

    @property
    def available(self):
        return int(self.limit / self.scale)

    def prepare(self, messages, schema):
        fitted, initial, total = fit(messages, self.available, schema)
        if self.trace:
            self.trace(
                f"输入估算 {math.ceil(total * self.scale)}/{self.limit} tokens · "
                f"工具定义 {schema} · 压缩节省 {initial - total} · 余量系数 {self.scale:.2f}",
            )
        return fitted, total

    def observe(self, estimated, actual):
        if estimated >= 128 and actual > 0:
            self.scale = max(self.scale, min(3.0, actual / estimated * 1.05))


def fit(messages, limit, schema=0):
    """只修改请求副本。优先裁剪历史问答和旧工具回包。"""
    rows = list(messages)
    costs = [message_cost(m) for m in rows]
    total = initial = sum(costs) + schema + 4

    def replace(i, message=None):
        nonlocal total
        cost = message_cost(message) if message is not None else 0
        total += cost - costs[i]
        rows[i], costs[i] = message, cost

    # 只有 History.build 生成的消息可按历史淘汰，不能误删真实问题、审查材料或摘要原文。
    pairs = {}
    background = []
    for i, msg in enumerate(rows):
        match = re.fullmatch(r"vm-[qa]-(\d+)", msg.id or "")
        if match:
            pairs.setdefault(int(match[1]), []).append(i)
        elif msg.id == "vm-summary" or (msg.id or "").startswith("vm-recap-"):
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
        if (
            total > limit
            and rows[i] is not None
            and ((rows[i].id or "").startswith("vm-recap-") or rows[i].id == "vm-summary")
        ):
            replace(i)
    for start, end in itertools.pairwise(rounds):
        if total <= limit:
            break
        # 整轮替换，避免留下没有对应调用的工具回包。
        for i in range(start + 1, end):
            if isinstance(rows[i], ToolMessage):
                replace(i)
        names = "、".join(call["name"] for call in rows[start].tool_calls)
        replace(start, HumanMessage(content=f"较早工具记录已压缩（仅作提示）：{names}"))
    if total > limit:
        for i in pairs.get(1, []):
            replace(i)
    # 最新回包仍过长时只裁掉完整字幕行，保留工具 ID、完整数字和原始引文。
    for i, msg in enumerate(rows):
        if total <= limit:
            break
        if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
            continue
        lines = msg.content.splitlines()
        while total > limit and sum(line.startswith("[S") for line in lines) > 1:
            lines.pop()
            replace(i, msg.model_copy(update={"content": "\n".join(lines) + "\n部分字幕已省略。"}))
    if total > limit:
        for i in pairs.get(0, []):
            replace(i)
    if total > limit:
        raise ContextLimitError(
            f"必要输入约 {total} tokens，预留余量后可用 {limit}。"
            "请缩短问题或减小检索范围，或在模型支持范围内调整 .env 中的 VIDEOMIND_CONTEXT_TOKENS。"
        )
    return [m for m in rows if m is not None], initial, total


@dataclass(frozen=True)
class Policy:
    mode: str
    threshold: float
    tokens: int
    chars: int
    limit: int

    @classmethod
    def load(cls):
        mode = os.getenv("VIDEOMIND_COMPRESSION_MODE", "auto").strip().lower()
        if mode not in ("auto", "manual", "off"):
            raise ValueError("VIDEOMIND_COMPRESSION_MODE 仅支持 auto、manual、off")
        threshold = 0.8
        if mode == "auto":
            try:
                threshold = float(os.getenv("VIDEOMIND_COMPRESSION_THRESHOLD", "0.8"))
            except ValueError:
                threshold = 0
            if not 0 < threshold <= 1:
                raise ValueError("VIDEOMIND_COMPRESSION_THRESHOLD 需大于 0 且不超过 1")
        cap = min(1000000, setting("CONTEXT_TOKENS", 1000000, 1024))
        window = setting("MODEL_CONTEXT_TOKENS", cap, 1024)
        limit = min(cap, window - setting("MAX_OUTPUT_TOKENS", 8192, 1))
        if limit < 1024:
            raise ValueError("模型窗口扣除输出预留后不足 1024 tokens，请检查 .env")
        return cls(mode, threshold, setting("HISTORY_TOKENS", 32000), setting("HISTORY_CHARS", 30000), limit)

    def budget(self):
        return ContextBudget(self.limit)

    def enabled(self):
        return self.tokens > 0 and self.chars > 0

    def triggered(self, messages, base, available):
        used = sum(message_cost(m) for m in messages)
        chars = sum(len(m.content) for m in messages)
        return (
            self.mode == "auto"
            and self.enabled()
            and max(used / self.tokens, chars / self.chars, (used + base) / available) >= self.threshold
        )
