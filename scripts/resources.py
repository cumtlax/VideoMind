"""查看队列和数据库快照，不读取用户消息或视频内容。"""

import json

import pika
from videomind.config import load_environment
from videomind.storage.database import connection
from videomind.workflow.queue import queue_status


def snapshot():
    with connection() as db:
        tasks = dict(
            db.execute("SELECT status,count(*) FROM video_tasks GROUP BY status")
        )
        pending, age = (
            db.execute("""SELECT count(*), coalesce(max(extract(epoch FROM now()-created_at)),0)::integer
          FROM video_tasks WHERE status IN ('PENDING','RETRYING') AND delivery_state<>'CONFIRMED'
          AND (next_retry_at IS NULL OR next_retry_at<=now())""").fetchone()
        )
    try:
        broker = queue_status()
    except (pika.exceptions.AMQPError, OSError, ValueError):
        broker = {"status": "unavailable"}
    return {
        "rabbitmq": broker,
        "tasks": tasks,
        "awaiting_dispatch": pending,
        "oldest_task_age_s": age,
    }


if __name__ == "__main__":
    load_environment()
    print(json.dumps(snapshot(), indent=2))
