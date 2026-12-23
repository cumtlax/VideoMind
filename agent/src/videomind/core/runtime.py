"""一次问答的请求上限、用量和恢复身份。"""
import json
from dataclasses import dataclass
from hashlib import sha256

from videomind.config import model_identity
from videomind.core.context import DEFAULT_LIMIT, ContextBudget, schema_cost


def job_key(question, history, strategy, vision, retrieval, context_tokens=DEFAULT_LIMIT, *, coverage=""):
    fields = ["agent-context-v9", coverage, context_tokens, question, [(m.type, m.content) for m in history], strategy, vision,
              retrieval, *model_identity()]
    return sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


@dataclass
class Usage:
    limit: int = 22
    calls: int = 0
    measured: int = 0
    inputs: int = 0
    outputs: int = 0

    def summary(self, prices=None):
        desc = f"模型请求 {self.calls}/{self.limit}，已报告用量 {self.measured} 次"
        if self.measured:
            desc += f"，输入 {self.inputs}，输出 {self.outputs} tokens"
        if prices and self.measured == self.calls:
            cost = (self.inputs * prices[0] + self.outputs * prices[1]) / 1_000_000
            desc += f"，预估费用 {cost:.6f}"
        return desc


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
            raise ValueError("达到本次模型请求上限，可提高 --max-calls 后重试")
        messages, estimated = self.context.prepare(messages, self.schema)
        self.last_input = tuple(messages)
        model = self.model
        u.calls += 1
        reply = model.invoke(messages)
        counts = reply.usage_metadata or {}
        self.context.observe(estimated, counts.get("input_tokens") or 0)
        if "input_tokens" in counts and "output_tokens" in counts:
            u.measured += 1
            u.inputs += counts["input_tokens"]
            u.outputs += counts["output_tokens"]
        return reply
