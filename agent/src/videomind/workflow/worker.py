"""数据库登记任务，RabbitMQ 负责投递。只有 I/O 线程接触 Pika。"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from contextvars import copy_context
from pathlib import Path

import pika
import psycopg
from openai import OpenAIError
from psycopg_pool import PoolTimeout

from videomind.config import asr_model, load_environment, setting
from videomind.runtime.model import service_error
from videomind.runtime.observability import configure, span, trace, valid_id
from videomind.storage import asr, cache
from videomind.storage.database import (
    DatabaseError,
    worker_connection,
)
from videomind.storage.repositories import TaskRepository
from videomind.video.media import InvalidMedia
from videomind.video.online import OnlineVideo, UnsupportedSource, is_bilibili_source
from videomind.video.transcription import BlockError
from videomind.workflow import queue as mq
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import TaskMessage, TaskPublisher, TaskQueue
from videomind.workflow.resume import ReplyLoop

LOGGER = logging.getLogger("videomind.workflow.worker")
DELAYS = (30, 120, 600)


def retry_delay(exc, generation):
    if isinstance(exc, OpenAIError) and getattr(exc, "status_code", None) in (401, 403, 404):
        return None
    if generation > len(DELAYS) or isinstance(exc, (FileNotFoundError, PermissionError, InvalidMedia,
                                                     BlockError, UnsupportedSource, asr.SubmissionStopped)):
        return None
    # 数据格式、约束、SQL 和数据库硬限制等错误重放同一输入无法恢复。
    state = exc.sqlstate if isinstance(exc, (DatabaseError, psycopg.Error)) else None
    if (state or "")[:2] in {"22", "23", "28", "42", "54", "0A"}:
        return None
    return DELAYS[generation - 1]


class VideoWorker:
    def __init__(self, queue=None, workflow=None):
        self.queue = queue or TaskQueue()
        self.workflow = workflow or VideoWorkflow()
        self.tasks = TaskRepository()
        self.publisher = TaskPublisher(queue=self.queue, tasks=self.tasks)
        self.next_cleanup = 0
        self.scan_interval = setting("QUEUE_SCAN_SECONDS", 10, 1)

    def process(self, body, correlation=None, parent=None):
        """返回 True 确认，False 死信。数据库异常向外传播，关闭连接以重投。"""
        try:
            message = TaskMessage.parse(body)
        except ValueError:
            return False
        # 各进程共用磁盘目录。在锁内重新读取代次和状态，避免并发重投重复解析。
        with cache.lock(f"task-{message.task_id}", timeout=-1):
            details = self.tasks.details(message.task_id)
            origin = (details.trace_id if details else None) or message.task_id
            with (
                trace(origin, parent if valid_id(correlation)==origin.hex else None),
                span("worker.process", task_id=message.task_id, generation=message.generation) as meta,
            ):
                return self._process(message, details, meta)

    def _process(self, message, details, meta):
        task_id, generation = message.task_id, message.generation
        if not details or details.generation != generation:
            meta["outcome"]="STALE"
            return True
        meta.update(video_id=details.video_id,conversation_id=details.conversation_id,source_type=details.source_type)
        if details.status == "FAILED":
            meta.update(outcome="FAILED",status="error")
            return False
        if not self.tasks.claim(task_id, generation):
            meta["outcome"]="SKIPPED"
            return True
        try:
            if details.source_type == "ONLINE":
                # 已排队的旧来源在发起任何网络请求前按不可重试终态结算。
                if not is_bilibili_source(details.source):
                    raise UnsupportedSource(
                        "该在线来源不在当前支持范围，仅保留历史记录，不能重新解析。"
                    )
                source = OnlineVideo(details.source)
            else:
                source = Path(details.media_path or details.source)
            kind, key = (
                ("sources", source.stem)
                if isinstance(source, OnlineVideo)
                else ("videos", cache.local_key(source))
            )
            with cache.lock(f"{kind}-{key}", timeout=-1):
                cache.record(key, video_id=details.video_id)
                result = self.workflow.run(source, video_id=details.video_id, task_id=task_id, model_name=asr_model())
                meta.update(
                    outcome=getattr(result,"status",None), completed_parts=getattr(result,"completed_parts",None),
                    parts=getattr(result,"total_parts",None),indexed=getattr(result,"indexed_count",None)
                )
        except Exception as exc:  # noqa: BLE001 - 隔离单任务故障，落库后才允许确认消息
            LOGGER.warning("任务 %s 第 %s 次处理失败（%s）", task_id, generation, type(exc).__name__)
            error = str(exc)[:240] if isinstance(exc, ValueError) else type(exc).__name__
            if isinstance(exc, OpenAIError):
                error = service_error(exc, "视觉模型")
            delay = retry_delay(exc, generation)
            status = self.tasks.record_failure(task_id, generation, error, delay)
            meta.update(status="error",outcome=status, error=type(exc).__name__,retry_seconds=delay)
            return status != "FAILED"
        return True

    def consume(self, lock, stop=None):
        # 长视频处理放在独立线程。主线程继续驱动心跳、补发和确认。
        queue = self.queue.open()
        channel = queue.channel
        capacity = min(8, setting("WORKER_CONCURRENCY", 2, 1))
        channel.basic_qos(prefetch_count=capacity)
        pending = {}
        next_scan = 0
        replies = None
        self.workflow.on_commit = None
        with ExitStack() as services, ThreadPoolExecutor(max_workers=capacity) as executor:

            def receive(ch, method, properties, body):
                pending[method.delivery_tag] = executor.submit(
                    copy_context().run, self.process, body, properties.correlation_id,
                    (properties.headers or {}).get("vm-parent")
                )

            consumer = channel.basic_consume(queue=mq.QUEUE, on_message_callback=receive, auto_ack=False)
            LOGGER.info("监听 %s", mq.QUEUE)
            while True:
                if stop is not None and stop.is_set():
                    if consumer:
                        channel.basic_cancel(consumer)
                        consumer = None
                    if not pending:
                        return
                if time.monotonic() >= next_scan:
                    lock.execute("SELECT 1")
                    if replies and not replies.thread.is_alive():
                        raise OSError("续答线程已退出")
                    if (
                        consumer
                        and not replies
                        and lock.execute("SELECT pg_try_advisory_lock(240003)").fetchone()[0]
                    ):
                        cache.migrate()
                        replies = services.enter_context(ReplyLoop(self.scan_interval, lock))
                        self.workflow.on_commit = replies.wake.set
                        LOGGER.info("负责补发与自动续答")
                    if consumer and replies:
                        self.publisher.republish_pending()
                        if time.monotonic() >= self.next_cleanup and setting("CACHE_AUTO_CLEAN", 0) == 1:
                            self.next_cleanup = time.monotonic() + 86400
                            try:
                                LOGGER.info(
                                    "%s",
                                    cache.report(
                                        clean=True,
                                        expired=True,
                                        apply=True,
                                        protected=TaskRepository().active_cache_keys(),
                                    ).splitlines()[0],
                                )
                            except (ValueError, OSError) as exc:
                                LOGGER.warning("本次缓存清理跳过（%s）", type(exc).__name__)
                    next_scan = time.monotonic() + self.scan_interval
                queue.connection.process_data_events(time_limit=0.25)
                for tag, future in list(pending.items()):
                    if not future.done():
                        continue
                    if self.workflow.on_commit:
                        self.workflow.on_commit()
                    next_scan = 0  # 释放用户额度后尽快补发下一项
                    del pending[tag]
                    if future.result():
                        channel.basic_ack(delivery_tag=tag)
                    else:
                        channel.basic_nack(delivery_tag=tag, requeue=False)

    def run_forever(self, stop=None):
        while stop is None or not stop.is_set():
            try:
                with worker_connection() as lock:
                    self.consume(lock, stop)
            except (pika.exceptions.AMQPError, psycopg.Error, OSError, ValueError, PoolTimeout) as exc:
                LOGGER.warning("连接中断（%s），稍后重连", type(exc).__name__)
            finally:
                with suppress(pika.exceptions.AMQPError, OSError):
                    self.queue.close()
            if stop is not None:
                stop.wait(3)
            else:
                time.sleep(3)


def run(stop=None):
    load_environment()
    logging.basicConfig(level=logging.WARNING)
    configure("worker")
    logging.getLogger("pika").setLevel(logging.WARNING)
    try:
        VideoWorker().run_forever(stop)
    except KeyboardInterrupt:
        LOGGER.info("Worker 已停止")
    except (ValueError, psycopg.Error) as exc:
        raise SystemExit(str(exc) if isinstance(exc, ValueError) else "数据库连接失败") from None
