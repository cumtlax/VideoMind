"""单 Worker 内的续答线程。等待期间只查询 PostgreSQL，模型不参与轮询。"""

import logging
from threading import Event, Thread

from openai import APIError
from psycopg_pool import PoolTimeout

from videomind.config import model_from_env, setting
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.core.runtime import MeteredModel, Usage
from videomind.storage import pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.v24_repositories import TaskRepository
from videomind.v24_agent import VideoAgent
from videomind.v24_tools import V24ToolContext
from videomind.workflow.coverage import AwaitVideo, require

LOG = logging.getLogger(__name__)


def check(req):
    tasks = req.spec["tasks"]
    rows = {str(r.id): r for r in TaskRepository().videos_for_conversation(req.session)}
    for video, task in tasks.items():
        row = rows.get(video)
        if not row or str(row.task_id) != task:
            raise ValueError("来源已变更，请按新视频重新提问。")
        require(row, req.spec["mode"], req.spec.get("start"), req.spec.get("end"))


def answer(req, factory=model_from_env):
    spec = req.spec
    policy = Policy.load()
    model = MeteredModel(factory, Usage(setting("MAX_CALLS", 96, 1)), policy.budget(), lazy=True)
    memory = History(MemoryStore(req.session), policy, model)
    memory.before = req.created
    ctx = V24ToolContext(req.session, req.video, vision=spec["vision"], pinned=spec["tasks"])
    ctx.resume_hint = f"\n本次为已就绪的后台续答。仅处理原请求，范围 {spec['mode']}，起止毫秒 {spec.get('start')} 到 {spec.get('end')}。"
    if spec["mode"] == "range":
        ctx.requested_range = (spec["start"], spec["end"])
    agent = VideoAgent(model, ctx)
    text = agent.ask(req.question, memory=memory)
    if not agent.evidence and not ctx.files:
        raise ValueError("未获取可核验的证据")
    if not ctx.summaries:
        text = ctx.partial_label() + text
    return text, agent.evidence, [*agent.tool_log, *({"file": str(p)} for p in ctx.files)]


def scan(responder=answer):
    for req in pending.waiting():
        error = None
        try:
            check(req)
        except AwaitVideo:
            continue
        except ValueError as exc:
            if str(exc).startswith("PostgreSQL"):
                raise
            error = str(exc)
        if not pending.claim(req):
            continue
        if error:
            pending.finish(req, error=error)
            continue
        try:
            result = responder(req)
            check(req)
        except (
            AwaitVideo,
            APIError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            PoolTimeout,
        ) as exc:
            LOG.warning("续答 %s 未完成（%s）", req.id, type(exc).__name__)
            pending.finish(req, error=f"未能生成已核实的回答（{type(exc).__name__}），可重新提问。")
        else:
            pending.finish(req, *result)


class ReplyLoop:
    def __init__(self, interval):
        self.interval = interval
        self.wake = Event()
        self.stop = Event()
        self.thread = Thread(target=self.run, name="videomind-replies")

    def __enter__(self):
        pending.recover()
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.wake.set()
        self.thread.join()

    def run(self):
        while not self.stop.is_set():
            self.wake.clear()
            try:
                scan()
            except Exception as exc:  # noqa: BLE001 - 隔离单次扫描故障，避免后台线程退出
                LOG.warning("续答扫描异常（%s）", type(exc).__name__)
                # 仅单线程扫描，异常中断的领取可以在下一次恢复。
                try:
                    pending.recover()
                except (ValueError, PoolTimeout, OSError):
                    LOG.warning("暂时无法恢复续答请求")
            if not self.stop.is_set():
                self.wake.wait(self.interval)
