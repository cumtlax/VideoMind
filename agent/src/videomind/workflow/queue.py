"""RabbitMQ 视频解析任务队列。"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from urllib.parse import quote
from uuid import UUID

import pika

from videomind.runtime.observability import span, span_id, trace, trace_id
from videomind.storage import dispatch
from videomind.storage.repositories import TaskRepository

EXCHANGE = "videomind.workflow"
ROUTING_KEY = "video.prepare"
QUEUE = "videomind.video.prepare"
FAILED_KEY = "video.failed"
DLQ = "videomind.video.dlq"


@dataclass(frozen=True)
class TaskMessage:
    task_id: UUID
    generation: int

    def body(self) -> bytes:
        return json.dumps(
            {"task_id": str(self.task_id), "generation": self.generation},
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def parse(cls, body: bytes) -> TaskMessage:
        try:
            data = json.loads(body.decode("utf-8"))
            task_id = UUID(str(data["task_id"]))
            generation = data["generation"]
            if type(generation) is not int or not 1 <= generation <= 2147483647 or len(data) != 2:
                raise ValueError
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("RabbitMQ 消息格式无效") from None
        return cls(task_id, generation)


def rabbit_url() -> str:
    value = os.getenv("RABBITMQ_URL", "").strip()
    if value:
        return value
    user = os.getenv("RABBITMQ_DEFAULT_USER", "")
    password = os.getenv("RABBITMQ_DEFAULT_PASS", "")
    if not user or not password:
        raise ValueError("请在 .env 配置本地 RabbitMQ 账号密码或 RABBITMQ_URL")
    return f"amqp://{quote(user, safe='')}:{quote(password, safe='')}@127.0.0.1:5672/%2F"


def queue_status():
    """被动检查实际消费队列，不声明、不创建、不消费消息。"""
    params = pika.URLParameters(rabbit_url())
    params.socket_timeout = 2
    params.stack_timeout = 4
    params.blocked_connection_timeout = 3
    broker = pika.BlockingConnection(params)
    try:
        state = broker.channel().queue_declare(queue=QUEUE, passive=True).method
        return {"consumers":state.consumer_count, "ready_messages":state.message_count}
    finally:
        if broker.is_open:
            broker.close()


def consumer_count():
    return queue_status()["consumers"]


class TaskQueue:
    def __init__(self, url: str | None = None):
        self.url = url or rabbit_url()
        self.connection = None
        self.channel = None

    def open(self):
        if self.connection and not self.connection.is_closed:
            return self
        params = pika.URLParameters(self.url)
        params.socket_timeout = 3
        params.stack_timeout = 6
        params.blocked_connection_timeout = 6
        self.connection = pika.BlockingConnection(params)
        self.channel = self.connection.channel()
        self.channel.exchange_declare(exchange=EXCHANGE, exchange_type="direct", durable=True)
        self.channel.queue_declare(
            queue=QUEUE,
            durable=True,
            arguments={
                "x-dead-letter-exchange": EXCHANGE,
                "x-dead-letter-routing-key": FAILED_KEY,
            },
        )
        self.channel.queue_bind(exchange=EXCHANGE, queue=QUEUE, routing_key=ROUTING_KEY)
        self.channel.queue_declare(queue=DLQ, durable=True)
        self.channel.queue_bind(exchange=EXCHANGE, queue=DLQ, routing_key=FAILED_KEY)
        self.channel.confirm_delivery()
        return self

    def close(self):
        if self.connection and not self.connection.is_closed:
            self.connection.close()
        self.connection = self.channel = None

    def publish(self, message: TaskMessage, *, mandatory: bool = True) -> bool:
        self.open()
        try:
            self.channel.basic_publish(
                exchange=EXCHANGE,
                routing_key=ROUTING_KEY,
                body=message.body(),
                mandatory=mandatory,
                properties=pika.BasicProperties(
                    correlation_id=trace_id(),
                    headers={"vm-parent": span_id()} if span_id() else None,
                    delivery_mode=pika.DeliveryMode.Persistent,
                    content_type="application/json",
                ),
            )
            # pika 的 BlockingChannel 在确认成功时可能返回 None，异常才表示失败。
            return True
        except (pika.exceptions.UnroutableError, pika.exceptions.NackError):
            return False


class TaskPublisher:
    """负责发布任务并在 RabbitMQ 确认后更新投递状态。"""

    def __init__(self, queue: TaskQueue | None = None, tasks: TaskRepository | None = None):
        self.queue = queue or TaskQueue()
        self.tasks = tasks or TaskRepository()

    def submit(self, task_id: UUID, generation: int | None = None) -> bool:
        details = self.tasks.details(task_id)
        if not details:
            if generation is not None:
                return False
            raise ValueError(f"找不到视频任务：{task_id}")
        generation = generation if generation is not None else details.generation
        origin = (details.trace_id or task_id).hex
        with (
            nullcontext() if trace_id()==origin else trace(origin),
            span("queue.publish", task_id=task_id, generation=generation) as meta,
        ):
            if not dispatch.reserve(task_id, generation):
                meta["outcome"]="DEFERRED"
                return False
            published = False
            try:
                published = bool(self.queue.publish(TaskMessage(task_id, generation)))
                meta["outcome"]="CONFIRMED" if published else "UNCONFIRMED"
                if not published:
                    meta["status"]="error"
                return published
            finally:
                dispatch.finish(task_id, generation, published)

    def republish_pending(self, limit: int = 50) -> int:
        return sum(self.submit(t, gen) for t, gen in self.tasks.pending_delivery(limit))
