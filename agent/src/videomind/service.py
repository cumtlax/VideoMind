"""会话应用服务。每个实例绑定一个可信会话，按顺序处理该会话的请求。"""

from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import UUID

from videomind.config import model_from_env, setting
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.context.session import ToolContext, progress
from videomind.core.agent import VideoAgent
from videomind.core.runtime import MeteredModel, Usage
from videomind.core.telemetry import trace_sink
from videomind.core.tools import build_tools
from videomind.storage import cache, pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.repositories import (
    ConversationRepository,
    TaskRepository,
    UserRepository,
    VideoRepository,
)
from videomind.workflow.coverage import AwaitVideo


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
    ctx = agent.context
    text = agent.ask(question, memory=history)
    if ctx.pinned is not None:
        if not agent.evidence and not ctx.files:
            raise ValueError("未获取可核验的证据")
        if len(ctx.pinned) > 1 and set(ctx.pinned) - {item["video_id"] for item in agent.evidence}:
            raise ValueError("跨视频回答缺少部分视频的证据")
    if (agent.evidence or ctx.pinned is not None) and not ctx.summaries:
        text = ctx.partial_label() + text
    return text, agent.evidence, [*agent.tool_log, *({"file": str(p)} for p in ctx.files)]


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
        rows = self.videos()
        self.current_video_id = next((r.id for r in rows if r.current), rows[-1].id if rows else None)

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
        return ToolContext(self.conversation_id, self.current_video_id, vision=self.vision)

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
        return MeteredModel(self._ensure_model, Usage(setting("MAX_CALLS", 96, 1)), self.budget, lazy=True)

    def ask(self, question: str) -> ChatReply:
        model = self.metered()
        history = History(self.store, self.policy, model)
        ctx = self.context()
        agent = VideoAgent(model, ctx, trace=self.trace)
        try:
            text, evidence, artifacts = generate_answer(agent, question, history)
        except AwaitVideo as wait:
            return self._defer(question, history.version, ctx, wait, model.usage)
        finally:
            self.current_video_id = ctx.current_video_id
            if self.trace:
                self.trace("[本轮]", model.usage.summary())

        turn_id = self.store.save(
            ctx.current_video_id,
            question,
            text,
            evidence,
            scope=ctx.scope(),
            version=history.version,
            correction=agent.correction,
            artifacts=artifacts,
        )
        return ChatReply(turn_id, text, model.usage, evidence, artifacts)

    def _defer(self, question, version, ctx, wait, usage):
        targets = ctx.touched | {wait.row.id}
        tasks = {
            str(r.id): str(r.task_id) for r in ctx.videos() if r.id in targets or str(r.id) in ctx.task_ids
        }
        if any(tasks.get(k) != v for k, v in ctx.task_ids.items()):
            raise ValueError("视频任务已变化，请重试")
        current = str(ctx.current_video_id)
        spec = dict(
            wait.spec,
            tasks=tasks,
            vision=self.vision,
            trace=bool(self.trace),
            current=current if current in tasks else str(wait.row.id),
            needs=ctx.needs,
        )
        turn_id, status, created = pending.enqueue(self.store, version, question, wait.row, spec)
        if created:
            label = f"「{wait.row.title}」" if len(tasks) == 1 else f"{len(tasks)} 个视频的"
            message = f"{label}资料尚未覆盖所需范围，问题已保存，资料就绪后会自动回答。"
        elif status == "COMPLETED":
            message = "已自动回答"
        else:
            message = "该问题已在等待或处理，无需重复提交。"
        return ChatReply(turn_id, progress(wait.row) + "\n" + message, usage, wait_status=status)

    def listing(self):
        return self.context().listing()

    def progress(self):
        if not self.current_video_id:
            return None, []
        row = self.context().select()
        return row, pending.for_task(self.conversation_id, row.task_id)

    def history(self, *, limit=10, offset=0):
        return self.store.turns(limit=limit, offset=offset)

    def compact(self):
        if self.policy.mode == "off" or not self.policy.enabled():
            return None
        model = self.metered()
        history = History(self.store, self.policy, model)
        try:
            return [(scope, history.build(scope, "", manual=True)[1]) for scope in self.store.scopes()]
        finally:
            if self.trace:
                self.trace("[手动压缩]", model.usage.summary())

    def clear_snapshot(self):
        return self.store.clear_snapshot()

    def clear(self, snapshot):
        self.store.clear(*snapshot)

    def notices(self, *, include_waiting=False):
        return pending.notices(self.conversation_id, include_waiting=include_waiting)

    def acknowledge(self, message_id):
        pending.acknowledge(self.conversation_id, message_id)

    def cache_report(self, video_id="", *, expired=False, clean=False, apply=False):
        protected = TaskRepository().active_cache_keys() if clean else set()
        if not video_id:
            return cache.report(expired=expired, clean=clean, apply=apply, protected=protected)
        row = self.context().select(video_id)
        video = VideoRepository().get(row.id)
        keys = cache.keys_for(row.id, video.source, video.source_type)
        return f"{row.title}（相同来源的会话共用）\n" + cache.report(
            keys, clean=clean, apply=apply, protected=protected
        )
