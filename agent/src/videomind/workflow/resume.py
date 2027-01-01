"""协调进程内的续答线程。等待期间只查询 PostgreSQL，模型不参与轮询。"""

import logging
from dataclasses import asdict
from threading import Event, Thread
from time import perf_counter
from uuid import UUID

import psycopg
from filelock import Timeout
from openai import APIError
from psycopg_pool import PoolTimeout

from videomind.config import model_from_env
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.observability import span, trace
from videomind.runtime.resources import CapacityTimeout
from videomind.runtime.telemetry import observe_progress
from videomind.service import generate_answer
from videomind.storage import cache, pending
from videomind.storage.cleanup import drain_cleanup
from videomind.storage.conversation import MemoryStore
from videomind.storage.repositories import TaskRepository
from videomind.workflow.coverage import AwaitVideo, require_all

LOG = logging.getLogger(__name__)


def requirements(spec):
    if "needs" in spec:
        return spec["needs"]
    # 兼容升级前已经等待的请求。
    need = {k: spec.get(k) for k in ("mode", "start", "end")}
    return {video: [need] for video in spec["tasks"]}


def check(req):
    tasks = req.spec["tasks"]
    rows = {str(r.id): r for r in TaskRepository().videos_for_conversation(req.session)}
    needs = requirements(req.spec)
    requests = []
    for video, task in tasks.items():
        row = rows.get(video)
        if not row or str(row.task_id) != task:
            raise ValueError("来源已变更，请按新视频重新提问。")
        requests.extend((row, spec) for spec in needs.get(video, [{"mode": "any"}]))
    require_all(requests)


def answer(req, factory=model_from_env):
    spec = req.spec
    policy = Policy.load()
    prior = spec.get("prior_usage", {})
    model = MeteredModel(factory, Usage.for_turn(prior), policy.budget(), lazy=True)
    started = perf_counter()
    memory = History(MemoryStore(req.session), policy, model)
    memory.before = req.created
    current = UUID(spec["current"]) if spec.get("current") else req.video
    ctx = ToolContext(req.session, current, vision=spec["vision"], pinned=spec["tasks"])
    ctx.limits = requirements(spec)
    ctx.plan_on_resume = bool(spec.get("plan_on_resume")) and len(ctx.pinned) == 1
    ctx.touched.update(UUID(video) for video in spec["tasks"])
    ctx.visualization_context = spec.get("visualization_context")
    ctx.learning_goals = tuple(spec.get("learning_goals", ()))
    ctx.resume_hint = f"\n后台续答。按视频 UUID 分别核实以下原请求范围，时间单位毫秒：{ctx.limits}"
    agent = VideoAgent(model, ctx)
    try:

        def publish(step):
            if req.claimed_at is not None:
                pending.progress(req, ctx.steps)

        with observe_progress(publish):
            result = generate_answer(agent, req.question, memory)
    finally:
        model.usage.duration_ms = prior.get("duration_ms", 0) + round((perf_counter() - started) * 1000)
        req.usage.update(asdict(model.usage))
    for artifact in result[2]:
        if "usage" in artifact:
            artifact["usage"] = dict(req.usage)
    return result


def scan(responder=answer, *, leader=None, stop=None):
    for req in pending.waiting():
        if stop is not None and stop.is_set():
            return
        try:
            with cache.lock(f"reply-{req.session}", timeout=0):
                _respond(req, responder, leader)
        except Timeout:
            continue


def _respond(req, responder, leader):
    error = None
    try:
        check(req)
    except AwaitVideo:
        return
    except ValueError as exc:
        if str(exc).startswith("PostgreSQL"):
            raise
        error = str(exc)
    if not pending.claim(req, leader):
        return
    with trace(req.spec.get("trace_id") or req.id, req.spec.get("parent_span_id")), span(
        "reply.resume", conversation_id=req.session, turn_id=req.id, task_id=req.task
    ) as meta:
        _finish_claim(req,responder,error,meta)


def _retry_delay(exc):
    # 不重放结果未知的模型超时、权限/余额错误或未通过核验的回答。
    if isinstance(exc, (CapacityTimeout, PoolTimeout)):
        return 3
    if isinstance(exc, APIError) and getattr(exc, "status_code", None) in (429, 503):
        delay = exc.response.headers.get("retry-after", "5")
        if delay.isdecimal() and len(delay) <= 3 and int(delay) <= 60:
            return max(3, int(delay))
    return None


def _finish_claim(req,responder,error,meta):
    if error:
        meta.update(status="error",error="SourceChanged")
        pending.finish(req, error=error)
        return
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
        if isinstance(exc, AwaitVideo):
            video = str(exc.row.id)
            if (req.spec["tasks"].get(video) == str(exc.row.task_id)
                    and pending.wait_for_full(req, video)):
                meta.update(outcome="WAITING_FOR_VIDEO")
                return
        delay = _retry_delay(exc)
        budget = req.usage or req.spec.get("prior_usage", {})
        if delay and "retry_at" not in req.spec and budget.get("calls", 0) < budget.get("limit", float("inf")):
            scheduled = pending.reschedule(req, delay)
            meta.update(outcome="RETRY" if scheduled else "STALE", error=type(exc).__name__)
            return
        meta.update(status="error",error=type(exc).__name__)
        LOG.warning("续答 %s 未完成（%s）", req.id, type(exc).__name__)
        pending.finish(req, error="本次自动回答未完成，可重新提问，无需重新上传视频。")
    else:
        if len(result) == 4:
            answer, evidence, artifacts, drafts = result
        else:
            answer, evidence, artifacts = result
            drafts = ()
        written = pending.finish(req, answer, evidence, artifacts, drafts=drafts)
        meta["outcome"] = "COMPLETED" if written else "STALE"


class ReplyLoop:
    def __init__(self, interval, leader):
        self.leader = leader
        self.interval = interval
        self.wake = Event()
        self.stop = Event()
        self.thread = Thread(target=self.run, name="videomind-replies")

    def __enter__(self):
        pending.recover(self.leader)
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
                drain_cleanup()
                scan(leader=self.leader, stop=self.stop)
            except Exception as exc:  # noqa: BLE001 - 隔离单次扫描故障，避免后台线程退出
                LOG.warning("续答扫描异常（%s）", type(exc).__name__)
                # 仅单线程扫描，异常中断的领取可以在下一次恢复。
                try:
                    pending.recover(self.leader)
                except (ValueError, PoolTimeout, OSError, psycopg.Error):
                    LOG.warning("协调连接失效，停止当前续答线程")
                    return
            if not self.stop.is_set():
                self.wake.wait(self.interval)
