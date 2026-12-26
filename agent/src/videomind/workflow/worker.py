"""数据库登记任务，RabbitMQ 负责投递。只有 I/O 线程接触 Pika。"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import pika
import psycopg
from psycopg_pool import PoolTimeout

from videomind.config import asr_model, load_environment, setting
from videomind.storage import cache
from videomind.storage.database import (
    DatabaseError,
    upgrade_worker_index,
    worker_lock,
)
from videomind.storage.repositories import TaskRepository
from videomind.video.media import InvalidMedia
from videomind.video.online import OnlineVideo
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import QUEUE, TaskMessage, TaskPublisher, TaskQueue
from videomind.workflow.resume import ReplyLoop

LOGGER = logging.getLogger("videomind.workflow.worker")
DELAYS = (30, 120, 600)


def retry_delay(exc, generation):
    if generation > len(DELAYS) or isinstance(exc, (FileNotFoundError, PermissionError, InvalidMedia)):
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

    def process(self, body):
        """返回 True 确认，False 死信。数据库异常向外传播，关闭连接以重投。"""
        try:
            message = TaskMessage.parse(body)
        except ValueError:
            return False
        task_id, generation = message.task_id, message.generation
        details = self.tasks.details(task_id)
        if not details or details.generation != generation:
            return True
        if details.status == "FAILED":
            return False
        if not self.tasks.claim(task_id, generation):
            return True
        try:
            source = (
                OnlineVideo(details.source)
                if details.source_type == "ONLINE"
                else Path(details.media_path or details.source)
            )
            kind, key = (
                ("sources", source.stem)
                if isinstance(source, OnlineVideo)
                else ("videos", cache.local_key(source))
            )
            with cache.lock(f"{kind}-{key}"):
                cache.record(key, video_id=details.video_id)
                self.workflow.run(
                    source, video_id=details.video_id, task_id=task_id, model_name=asr_model()
                )
        except Exception as exc:  # noqa: BLE001 - 隔离单任务故障，落库后才允许确认消息
            LOGGER.warning("任务 %s 第 %s 次处理失败（%s）", task_id, generation, type(exc).__name__)
            error = str(exc)[:240] if isinstance(exc, ValueError) else type(exc).__name__
            status = self.tasks.record_failure(task_id, generation, error, retry_delay(exc, generation))
            return status != "FAILED"
        return True

    def consume(self, lock):
        # 长视频处理放在独立线程。主线程继续驱动心跳、补发和确认。
        queue = self.queue.open()
        channel = queue.channel
        channel.basic_qos(prefetch_count=1)
        pending = None
        next_scan = 0
        with ThreadPoolExecutor(max_workers=1) as executor:

            def receive(ch, method, properties, body):
                nonlocal pending
                pending = (method.delivery_tag, executor.submit(self.process, body))

            channel.basic_consume(queue=QUEUE, on_message_callback=receive, auto_ack=False)
            LOGGER.info("监听 %s", QUEUE)
            while True:
                if time.monotonic() >= next_scan:
                    lock.execute("SELECT 1")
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
                if pending and pending[1].done():
                    self.workflow.on_commit()
                    tag, future = pending
                    pending = None
                    if future.result():
                        channel.basic_ack(delivery_tag=tag)
                    else:
                        channel.basic_nack(delivery_tag=tag, requeue=False)

    def run_forever(self):
        while True:
            try:
                with worker_lock() as lock:
                    upgrade_worker_index(lock)
                    self.consume_locked(lock)
            except (psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as exc:
                LOGGER.warning("数据库连接中断（%s），重新获取 Worker 锁", type(exc).__name__)
                time.sleep(3)

    def consume_locked(self, lock):
        with ReplyLoop(self.scan_interval) as replies:
            cache.migrate()
            self.workflow.on_commit = replies.wake.set
            while True:
                try:
                    self.consume(lock)
                except (pika.exceptions.AMQPError, OSError, ValueError, PoolTimeout) as exc:
                    LOGGER.warning("消费中断（%s），稍后重新连接", type(exc).__name__)
                finally:
                    with suppress(pika.exceptions.AMQPError, OSError):
                        self.queue.close()
                time.sleep(3)


def run():
    load_environment()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("pika").setLevel(logging.WARNING)
    try:
        VideoWorker().run_forever()
    except KeyboardInterrupt:
        LOGGER.info("Worker 已停止")
    except (ValueError, psycopg.Error) as exc:
        raise SystemExit(str(exc) if isinstance(exc, ValueError) else "数据库连接失败") from None
