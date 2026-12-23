"""每个子任务独占证据和产物，整个问题共享调用预算。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Budget:
    tools: int = 8
    frames: int = 4


@dataclass(kw_only=True)
class ToolContext:
    model: Any
    cues: tuple | list
    question: str
    video: Any
    history: tuple | list
    trace: bool
    index: Any
    budget: Budget
    link: Any
    memory: Any
    book: Any
    coverage: str
    region: tuple | None
    restricted: int
    scope: range | None
    visual: bool
    required: set
    need_quote: bool
    rewrite_followup: bool = False
    seen: dict = field(default_factory=dict)
    images: list = field(default_factory=list)
    pictures: dict = field(default_factory=dict)
    queries: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    result_evidence: dict = field(default_factory=dict)
    result_state: dict = field(default_factory=dict)
    summary_keys: dict = field(default_factory=dict)
    tool_errors: dict = field(default_factory=dict)

    def record_result(self, text, state, evidence="", preview=None):
        key = f"R{len(self.results) + 1}"
        self.results[key] = text
        self.result_evidence[key] = evidence
        self.result_state[key] = state
        return f"[{key}]\n{preview or text}\n如用户要求已全部完成，可输出 JSON results 数组引用该编号。"

    def deliver(self, keys, *, partial=False, extra=""):
        if (
            not isinstance(keys, list)
            or not keys
            or len(set(k for k in keys if isinstance(k, str))) != len(keys)
            or any(not isinstance(k, str) or k not in self.results for k in keys)
        ):
            raise ValueError("只能交付本轮工具实际返回的 R 编号")
        missing = []
        for kind, name in (("summary", "全片概括"), ("demo", "交互演示")):
            if kind not in self.required or any(kind in self.result_state[k] for k in keys):
                continue
            existing = next((k for k in reversed(self.results) if kind in self.result_state[k]), None)
            if existing:
                keys = [existing, *keys] if kind == "summary" else [*keys, existing]
            else:
                missing.append(name)
        if not extra and (self.visual or self.need_quote):
            missing.append("带截图引用的回答" if self.visual else "字幕原文")
        if missing and not partial and not (missing == ["全片概括"] and self.summary_keys.get(0) in keys):
            raise ValueError("尚未完成：" + "、".join(missing) + "。请继续取证或调用工具。")
        if partial and self.visual and not self.required:
            return "缺少可核实的画面回答，无法确认。"
        evidence = "\n\n".join(self.result_evidence[k] for k in keys if self.result_evidence[k])
        if self.memory is not None:
            if evidence:
                self.memory.answer_evidence = "\n\n".join(
                    filter(None, (self.memory.answer_evidence, evidence))
                )
                self.memory.last_evidence = evidence
            for key in keys:
                updates = self.result_state[key]
                if self.coverage:
                    updates = {k: v for k, v in updates.items() if k not in ("chapter", "summary")}
                self.memory.updates.update(updates)
        parts = [extra, *(self.results[k] for k in keys), *self.tool_errors.values()]
        if missing:
            parts.append("未完成：" + "、".join(missing))
        return "\n\n".join(filter(None, parts))
