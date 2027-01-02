"""会话应用服务。每个实例绑定一个可信会话，按顺序处理该会话的请求。"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from time import perf_counter
from uuid import UUID

from videomind.config import model_from_env
from videomind.context.tokens import Policy
from videomind.context.builder import History
from videomind.context.session import ToolContext, public_progress
from videomind.core.agent import VideoAgent
from videomind.core.tools import build_tools
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.observability import span, span_id, trace_id
from videomind.runtime.telemetry import record_steps, trace_sink
from videomind.storage import pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.repositories import (
    ConversationRepository,
    TaskRepository,
    UserRepository,
)
from videomind.workflow.readiness import AwaitVideo


@dataclass(frozen=True)
class ChatReply:
    """即时回答或待答回执。待答与最终回答共用 turn_id。"""

    turn_id: UUID
    text: str
    usage: Usage
    evidence: list = field(default_factory=list)
    artifacts: list = field(default_factory=list)
    wait_status: str | None = None


def generate_answer(agent: VideoAgent, question: str, history: History):
    """前台提问和后台续答共用取证、覆盖提示与产物收集，提交事务由各自调用方负责。"""
    started = perf_counter()
    ctx = agent.context
    with record_steps(ctx.steps):
        text = agent.ask(question, memory=history)
    if ctx.pinned is not None:
        if not agent.evidence:
            raise ValueError("未获取可核验的证据")
        if any(ctx.pinned.get(item["video_id"]) != item["task_id"] for item in agent.evidence):
            raise ValueError("续答证据与原视频任务不符")
    agent.model.usage.duration_ms = round((perf_counter() - started) * 1000)
    artifacts = [
        *agent.tool_log,
        *({"visualization_command": command} for command in getattr(ctx, "visualization_commands", [])),
        {"steps": ctx.steps, "trace_id": trace_id()},
        {"usage": asdict(agent.model.usage)},
    ]
    drafts = list(getattr(ctx, "learning_drafts", []) or [])
    return (
        text,
        agent.evidence,
        artifacts,
        drafts,
    )


class ChatService:
    def __init__(
        self,
        conversation_id: UUID,
        *,
        vision=False,
        trace: Callable[..., None] | None = None,
        model_factory=model_from_env,
    ):
        self.conversation_id = conversation_id
        self.store = MemoryStore(conversation_id)
        self.policy = Policy.load()
        self.budget = self.policy.budget()
        self.vision = vision
        self.trace = trace_sink(trace)
        self.model_factory = model_factory
        self.model = None
        self.submitted_task = None
        self.problem = None
        rows = self.videos()
        self.current_video_id = next(
            (r.id for r in rows if r.current), rows[-1].id if rows else None
        )

    @classmethod
    def open(cls, external_key: str, title: str, **options):
        """按调用方提供的身份和会话名创建或恢复会话。"""
        if not title.strip() or len(title) > 64:
            raise ValueError("会话名需为 1 到 64 个字符")
        user = UserRepository().get_or_create(external_key)
        return cls(ConversationRepository().get_or_create(user, title), **options)

    def videos(self):
        return TaskRepository().videos_for_conversation(self.conversation_id)

    def context(self):
        return ToolContext(
            self.conversation_id, self.current_video_id, vision=self.vision, problem=self.problem
        )

    def register(self, source: str) -> str:
        """登记调用方确认过的来源，普通问题不会触发本地路径解析。"""
        ctx = self.context()
        ctx.source = source
        load = next(tool for tool in build_tools(ctx) if tool.name == "load_video")
        result = load.invoke({"action": "open"})
        self.current_video_id = ctx.current_video_id
        return result

    def _ensure_model(self):
        if self.model is None:
            self.model = self.model_factory()
        return self.model

    def metered(self):
        self.budget.trace = self.trace
        return MeteredModel(
            self._ensure_model,
            Usage.for_turn(),
            self.budget,
            lazy=True,
        )

    def ask(self, question: str, visualization_context: dict | None = None, *, validated_trace=None) -> ChatReply:
        started = perf_counter()
        with span("chat", conversation_id=self.conversation_id) as meta:
            reply = self._ask(question, visualization_context, validated_trace)
            # 已生成回答的耗时与写入历史的快照一致。待答回执只计本次请求。
            if reply.wait_status:
                reply.usage.duration_ms = round((perf_counter() - started) * 1000)
            u = reply.usage
            meta.update(turn_id=reply.turn_id, outcome=reply.wait_status or "COMPLETED",
                        call_count=u.calls, unmetered_calls=u.calls-u.measured, input_tokens=u.inputs,
                        output_tokens=u.outputs,evidence_count=len(reply.evidence))
            return reply

    def _ask(self, question, visualization_context=None, validated_trace=None):
        model = self.metered()
        history = History(self.store, self.policy, model)
        ctx = self.context()
        ctx.visualization_context = visualization_context
        ctx.validated_trace = validated_trace
        agent = VideoAgent(model, ctx, trace=self.trace)
        started = perf_counter()
        try:
            if self.submitted_task:
                row = ctx.select()
                if row.task_id != self.submitted_task:
                    raise ValueError("视频任务已变化，请重试")
                if row.status not in ("READY", "FAILED", "CANCELLED"):
                    ctx.plan_on_resume = True
                    ctx.need(row)
            text, evidence, artifacts, drafts = generate_answer(agent, question, history)
            if (ctx.operation and not ctx.seen and not evidence
                    and agent.plan.mode not in ("operation", "chat", "feedback", "knowledge")
                    and ctx.current_video_id):
                row = ctx.select()
                if row.status not in ("READY", "FAILED", "CANCELLED"):
                    ctx.need(row)
        except AwaitVideo as wait:
            model.usage.duration_ms = round((perf_counter() - started) * 1000)
            return self._defer(question, history.version, ctx, wait, model.usage)
        finally:
            self.current_video_id = ctx.current_video_id
            if self.trace:
                self.trace("[本轮]", model.usage.summary())

        scope = ctx.scope()
        focus = scope[0] if len(scope) == 1 and evidence else None
        turn_id = self.store.save(
            ctx.current_video_id,
            question,
            text,
            evidence,
            scope=scope,
            follow_video=focus,
            version=history.version,
            artifacts=artifacts,
            drafts=drafts,
        )
        if focus is not None and focus != ctx.current_video_id:
            self.current_video_id = next(
                (r.id for r in self.videos() if r.current), ctx.current_video_id
            )
        return ChatReply(turn_id, text, model.usage, evidence, artifacts)

    def _defer(self, question, version, ctx, wait, usage):
        video = str(wait.row.id)
        if ctx.touched - {wait.row.id} or set(ctx.task_ids) - {video}:
            raise ValueError(ctx.single_video_notice())
        row = ctx.select(video)
        if row.task_id != wait.row.task_id or ctx.task_ids.get(video, str(row.task_id)) != str(row.task_id):
            raise ValueError("视频任务已变化，请重试")
        spec = dict(
            tasks={video: str(row.task_id)},
            vision=self.vision,
            trace_id=trace_id(),
            parent_span_id=span_id(),
            current=video,
            plan_on_resume=bool(ctx.plan_on_resume or ctx.learning),
            prior_usage=asdict(usage),
        )
        if ctx.learning_goals:
            spec["learning_goals"] = list(ctx.learning_goals)
            spec["original_code"] = ctx.original_code
        if ctx.problem:
            spec["problem"] = ctx.problem
        if ctx.visualization_context:
            spec["visualization_context"] = ctx.visualization_context
        turn_id, status, created = pending.enqueue(
            self.store, version, question, wait.row, spec, steps=ctx.steps
        )
        if created:
            message = f"「{wait.row.title}」正在解析，问题已保存，资料就绪后会自动回答。"
        elif status == "COMPLETED":
            message = "已自动回答"
        else:
            message = "该问题已在等待或处理，无需重复提交。"
        return ChatReply(
            turn_id, public_progress(wait.row) + "\n" + message, usage, wait_status=status
        )

    def history(self, *, limit=10, offset=0):
        return self.store.turns(limit=limit, offset=offset)

    def compact(self):
        if self.policy.mode == "off" or not self.policy.enabled():
            return None
        model = self.metered()
        history = History(self.store, self.policy, model)
        try:
            return [
                (scope, history.build(scope, "", manual=True)[1])
                for scope in self.store.scopes()
            ]
        finally:
            if self.trace:
                self.trace("[手动压缩]", model.usage.summary())
