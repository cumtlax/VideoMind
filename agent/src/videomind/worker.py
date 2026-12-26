"""数据库登记任务，RabbitMQ 负责投递。只有 I/O 线程接触 Pika。"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pika
import psycopg

from videomind.config import asr_model, load_environment, setting
from videomind.resume import ReplyLoop
from videomind.storage.v24_database import worker_lock
from videomind.storage.v24_repositories import TaskRepository
from videomind.video.online import OnlineVideo
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import QUEUE, TaskMessage, TaskPublisher, TaskQueue

LOGGER = logging.getLogger("videomind.worker")
DELAYS = (30, 120, 600)


class VideoWorker:
    def __init__(self, queue=None, workflow=None):
        self.queue = queue or TaskQueue()
        self.workflow = workflow or VideoWorkflow()
        self.tasks = TaskRepository()
        self.publisher = TaskPublisher(queue=self.queue, tasks=self.tasks)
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
            self.workflow.run(source, video_id=details.video_id, task_id=task_id, model_name=asr_model())
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("PostgreSQL"):
                raise
            LOGGER.warning("任务 %s 第 %s 次处理失败（%s）", task_id, generation, type(exc).__name__)
            error = str(exc)[:240] if isinstance(exc, ValueError) else type(exc).__name__
            now = datetime.now(UTC)
            if generation > len(DELAYS):
                self.tasks.update(task_id, status="FAILED", finished_at=now, error_message=error)
                return False
            self.tasks.update(
                task_id,
                status="RETRYING",
                generation=generation + 1,
                delivery_state="PENDING",
                next_retry_at=now + timedelta(seconds=DELAYS[generation - 1]),
                error_message=error,
            )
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
        with worker_lock() as lock, ReplyLoop(self.scan_interval) as replies:
            self.workflow.on_commit = replies.wake.set
            while True:
                try:
                    self.consume(lock)
                except (pika.exceptions.AMQPError, OSError, ValueError) as exc:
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
