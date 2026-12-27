"""一次问答的请求上限与用量统计。"""

from dataclasses import dataclass

from videomind.context.tokens import ContextBudget, schema_cost
from videomind.core.telemetry import measure


@dataclass
class Usage:
    limit: int = 22
    calls: int = 0
    measured: int = 0
    inputs: int = 0
    outputs: int = 0

    def record(self, reply):
        """优先使用 LangChain 统一字段，兼容接口只返回原始 usage 的情况。"""
        counts = getattr(reply, "usage_metadata", None) or {}
        if not counts:
            metadata = getattr(reply, "response_metadata", None) or {}
            counts = metadata.get("token_usage") or metadata.get("usage") or {}
        if not isinstance(counts, dict):
            return 0
        inputs = counts.get("input_tokens", counts.get("prompt_tokens"))
        outputs = counts.get("output_tokens", counts.get("completion_tokens"))
        if type(inputs) is not int or inputs < 0:
            return 0
        if type(outputs) is int and outputs >= 0:
            self.measured += 1
            self.inputs += inputs
            self.outputs += outputs
        return inputs

    def summary(self):
        prefix = f"主模型调用 {self.calls}/{self.limit} 次"
        if not self.calls:
            return prefix + " · 未调用主模型"
        if not self.measured:
            return prefix + " · 未收到 Token 用量"
        coverage = "" if self.measured == self.calls else f" · 仅统计已返回用量的 {self.measured}/{self.calls} 次"
        return (f"{prefix}{coverage} · 输入 {self.inputs:,} · 输出 {self.outputs:,}"
                f" · 合计 {self.inputs+self.outputs:,} tokens")


class MeteredModel:
    def __init__(self, model, usage, context=None, schema=0, *, lazy=False):
        self._model = model
        self.lazy = lazy
        self.usage = usage
        self.context = context or ContextBudget()
        self.schema = schema
        self.last_input = ()

    @property
    def model(self):
        if self.lazy:
            self._model = self._model()
            self.lazy = False
        return self._model

    def bind_tools(self, tools):
        return MeteredModel(self.model.bind_tools(tools), self.usage, self.context, schema_cost(tools))

    @property
    def remaining(self):
        return self.usage.limit - self.usage.calls

    def invoke(self, messages):
        u = self.usage
        if u.calls >= u.limit:
            raise ValueError("达到本次模型请求上限，可提高 .env 中的 VIDEOMIND_MAX_CALLS 后重试")
        messages, estimated = self.context.prepare(messages, self.schema)
        self.last_input = tuple(messages)
        model = self.model
        u.calls += 1
        with measure("model", step=u.calls, tools_enabled=bool(self.schema)) as event:
            reply = model.invoke(messages)
            inputs, outputs, measured = u.inputs, u.outputs, u.measured
            self.context.observe(estimated, u.record(reply))
            if event is not None and u.measured > measured:
                event.update(input_tokens=u.inputs - inputs, output_tokens=u.outputs - outputs)
        return reply
