"""一次问答的请求上限与用量统计。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from threading import Lock
from time import perf_counter, sleep
from urllib.parse import urlparse

from openai import APIStatusError

from videomind.config import setting
from videomind.context.tokens import ContextBudget, schema_cost
from videomind.runtime.resources import slot
from videomind.runtime.telemetry import measure

# SDK 的读超时不能约束一直有数据到达的请求。额外限制调用方等待的墙钟时间。
_requests = ThreadPoolExecutor(max_workers=32, thread_name_prefix="model-request")


def service_error(exc, service="模型"):
    """只暴露可操作的分类，不回显供应商响应、请求或密钥。"""
    status = getattr(exc, "status_code", None)
    if status == 401:
        return f"{service}鉴权失败，请检查百炼密钥和地域。"
    if status in (403, 429):
        detail = str(getattr(exc, "body", "")).lower()
        if "free quota" in detail or "freequota" in detail:
            return f"{service}免费额度已用完，请检查百炼的免费额度和计费设置。"
        if "insufficient_quota" in detail or "quota exhausted" in detail:
            return f"{service}调用额度不足，请检查百炼配额和计费状态。"
        if status == 403:
            return f"{service}访问被拒绝，请检查模型权限和可用额度。"
        return f"{service}请求受限，请稍后重试。"
    if status == 404:
        return f"{service}接口或模型不可用，请检查模型名称和地域。"
    if isinstance(exc, TimeoutError) or type(exc).__name__ == "APITimeoutError":
        return f"{service}请求超时，请稍后重试。"
    return f"{service}服务暂不可用，请稍后重试。"


class ModelDeadline(TimeoutError):
    pass


def _bounded_call(model, messages, options, deadline, event):
    def request():
        # 超时后不把仍在执行的调用当成空闲名额，避免重试造成并发放大。
        with slot("LLM", event):
            if perf_counter() >= deadline:
                raise ModelDeadline("模型排队超时")
            return model.invoke(messages, **options)

    job = _requests.submit(copy_context().run, request)
    try:
        return job.result(timeout=max(0, deadline - perf_counter()))
    except TimeoutError as exc:
        if job.done():
            raise
        job.cancel()
        raise ModelDeadline("本次模型调用已超时") from exc


def invoke_at(model, stage, messages):
    """给审计事件标注调用目的，普通 LangChain 接口仍只接收 messages。"""
    if isinstance(model, MeteredModel):
        return model.invoke(messages, stage=stage)
    return model.invoke(messages)


@dataclass
class Usage:
    limit: int = 22
    calls: int = 0
    measured: int = 0
    inputs: int = 0
    outputs: int = 0
    duration_ms: int = 0

    def __post_init__(self):
        self.lock = Lock()
        self.deadline = None

    @classmethod
    def for_turn(cls, prior=None):
        """重试和后台续答沿用原轮次累计值，不把等待视频的时间计入执行时间。"""
        prior = prior or {}
        maximum = setting("MAX_CALLS", 96, 1)
        usage = cls(min(maximum, prior.get("limit", maximum)))
        for name in ("calls", "measured", "inputs", "outputs", "duration_ms"):
            setattr(usage, name, prior.get(name, 0))
        return usage

    def time_left(self):
        return float("inf") if self.deadline is None else self.deadline - perf_counter()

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
        coverage = (
            ""
            if self.measured == self.calls
            else f" · 仅统计已返回用量的 {self.measured}/{self.calls} 次"
        )
        return (
            f"{prefix}{coverage} · 输入 {self.inputs:,} · 输出 {self.outputs:,}"
            f" · 合计 {self.inputs + self.outputs:,} tokens"
        )


class MeteredModel:
    def __init__(self, model, usage, context=None, schema=0, *, lazy=False):
        self._model = model
        self.lazy = lazy
        self.usage = usage
        self.context = context or ContextBudget()
        self.schema = schema
        self.last_input = ()
        self.fast = False
        self.reserve = 0

    @property
    def model(self):
        if self.lazy:
            self._model = self._model()
            self.lazy = False
        return self._model

    def bind_tools(self, tools):
        if not tools:
            return self
        bound = MeteredModel(self.model.bind_tools(tools), self.usage, self.context, schema_cost(tools))
        bound.fast = self.fast
        bound.reserve = self.reserve
        return bound

    @property
    def remaining(self):
        return 0 if self.usage.time_left() <= 0 else max(0, self.usage.limit - self.usage.calls - self.reserve)

    def invoke(self, messages, *, stage="agent", response_format=None):
        # 只重试供应商明确拒绝的请求，超时后不盲目重发。每次尝试单独计量。
        try:
            return self._invoke(messages, stage, response_format)
        except APIStatusError as exc:
            if exc.status_code not in (429, 503) or stage == "query_rewrite" or not self.remaining:
                raise
            delay = exc.response.headers.get("retry-after", "1")
            if not delay.isdecimal() or len(delay)>2 or int(delay)>3:
                raise
            if self.usage.time_left() <= int(delay) + 1:
                raise
            sleep(max(0.25, int(delay)))
            return self._invoke(messages, stage, response_format)

    def _invoke(self, messages, stage, response_format=None):
        u = self.usage
        if u.calls >= u.limit:
            raise ValueError("达到本次模型请求上限，可提高 .env 中的 VIDEOMIND_MAX_CALLS 后重试")
        messages, estimated = self.context.prepare(messages, self.schema)
        self.last_input = tuple(messages)
        model = self.model
        with u.lock:
            reserve = self.reserve + (3 if stage == "query_rewrite" else 0)
            if u.calls >= u.limit - reserve:
                raise ValueError("达到本次模型请求上限")
            if u.deadline is None:
                u.deadline = perf_counter() + setting("MODEL_TURN_SECONDS", 120, 1) - u.duration_ms / 1000
            if u.time_left() <= 0:
                raise ModelDeadline("本轮模型时间预算已耗尽")
            u.calls += 1
            step = u.calls
        # 仅对已验证的直连服务切换模式，生成和独立核验分别计量。
        fast = (self.fast and self.schema > 0) or (
            stage in {"plan", "visual_plan", "intent", "conversation", "discuss", "chat_review", "analysis_review",
                      "summary", "summary_recovery", "summary_rewrite", "summary_review", "consistency", "gaps", "reconcile",
                      "comparison_extract", "comparison_review", "fact_check", "repair_facts", "query_rewrite", "correct", "repair", "frame_retry"}
            and supports_fast(model)
        )
        start = perf_counter()
        with measure(
            "model",
            step=step,
            stage=stage,
            model=getattr(getattr(model,"bound",model),"model_name",None),
            fast=fast,
            estimated_tokens=estimated,
            schema_tokens=self.schema,
            tools_enabled=bool(self.schema),
        ) as event:
            options = {"extra_body": {"enable_thinking": False}} if fast else {}
            if fast and response_format:
                options["response_format"] = response_format
            elif fast and stage in {"discuss", "intent"}:
                options["response_format"] = {"type": "json_object"}
            if stage == "query_rewrite":
                options.update(max_tokens=160, timeout=6, temperature=0)
            if stage == "intent":
                options.update(timeout=15, temperature=0)
            seconds = min(setting("MODEL_CALL_SECONDS", 30, 1), options.get("timeout", float("inf")))
            reply = _bounded_call(model, messages, options, min(start + seconds, u.deadline), event)
            with u.lock:
                inputs, outputs, measured = u.inputs, u.outputs, u.measured
                self.context.observe(estimated, u.record(reply))
                measured = u.measured > measured
                inputs, outputs = u.inputs - inputs, u.outputs - outputs
            if measured and event is not None:
                usage = getattr(reply, "usage_metadata", None) or {}
                event.update(
                    input_tokens=inputs,
                    output_tokens=outputs,
                    reasoning_tokens=(usage.get("output_token_details") or {}).get("reasoning"),
                    cached_tokens=(usage.get("input_token_details") or {}).get("cache_read"),
                )
            if self.context.trace:
                self.context.trace(
                    f"[模型 #{step}] {stage} · {round((perf_counter() - start) * 1000)} ms · "
                    + (f"输入 {inputs} 输出 {outputs}" if measured else "用量未知")
                )
        return reply


def supports_fast(model):
    base = getattr(model, "openai_api_base", None)
    return (
        isinstance(base, str)
        and (urlparse(base).hostname or "").endswith((".aliyuncs.com", ".aliyun.com"))
        and str(getattr(model, "model_name", "")).startswith(("qwen", "deepseek-v4.1-flash"))
        and getattr(model, "extra_body", None) in (None, {"enable_thinking": False})
    )
