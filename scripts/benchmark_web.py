"""本机独立库与队列，执行 uv run python -m scripts.benchmark_web。"""

import json
import multiprocessing
import os
import secrets
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import UUID

import httpx
import uvicorn
from psycopg.conninfo import conninfo_to_dict
from videomind.config import database_dsn, load_environment
from videomind.storage import cache
from videomind.storage.database import connection, worker_connection
from videomind.storage.repositories import TaskRepository
from videomind.workflow import queue as mq
from videomind.workflow.worker import VideoWorker

from backend.main import create_app
from evaluation.workspace import isolated_database, isolated_queue


def consume(stop, root, routing, pause):
    # spawn 子进程只继承临时库和专用队列，不能在子进程重新加载正式 .env。
    cache.ROOT = root
    mq.EXCHANGE, mq.QUEUE, mq.DLQ = routing
    worker = VideoWorker()
    if pause:
        update = worker.workflow.tasks.update

        def checkpoint(task_id, **fields):
            update(task_id, **fields)
            if fields.get("status") == "PARTIAL" and fields["completed_parts"] == 1:
                # 父进程在这个确定的提交点模拟崩溃，消息尚未 ACK。
                time.sleep(60)

        worker.workflow.tasks.update = checkpoint
    try:
        with worker_connection() as lock:
            worker.consume(lock, stop)
    finally:
        worker.queue.close()


@contextmanager
def process(pause=False):
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    routing = mq.EXCHANGE, mq.QUEUE, mq.DLQ
    proc = ctx.Process(target=consume, args=(stop, cache.ROOT, routing, pause))
    proc.start()
    try:
        yield proc
    finally:
        if proc.is_alive():
            stop.set()
            proc.join(15)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        proc.close()


def until(condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            raise TimeoutError("等待任务或消费者超时")
        time.sleep(0.1)


def failover(client, cid, repo):
    folder = Path(os.environ["VIDEOMIND_UPLOAD_DIR"])
    source = folder / "takeover.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n第一段\n\n2\n00:01:31,000 --> 00:01:33,000\n第二段\n",
        encoding="utf8",
    )

    def register(path):
        return repo.register(UUID(cid), str(path), "LOCAL", path.stem, "test")[1]

    def first_part(task):
        with connection() as db:
            return db.execute(
                "SELECT id,updated_at FROM video_parts WHERE task_id=%s AND part_number=0 AND status='READY'",
                (task,),
            ).fetchone()

    assert client.get("/ready").status_code == 503
    with process(pause=True) as first:
        until(lambda: client.get("/ready").status_code == 200)
        task = register(source)
        until(lambda: repo.details(task).status == "PARTIAL")
        checkpoint = first_part(task)
        assert checkpoint
        with process() as second:
            until(lambda: client.get("/ready").json().get("consumers") == 2)
            assert first.is_alive() and second.is_alive() and first.pid != second.pid
            start = time.perf_counter()
            first.terminate()
            first.join(8)
            assert not first.is_alive()
            # 此任务只入库，不主动投递。只能由新协调者发现并补发。
            probe = folder / "probe.srt"
            probe.write_text("1\n00:00:00,000 --> 00:00:02,000\n补发\n", encoding="utf8")
            unsubmitted = register(probe)
            until(lambda: client.get("/ready").status_code == 200)
            takeover = time.perf_counter() - start
            until(lambda: all(repo.details(t).status == "READY" for t in (task, unsubmitted)))
            assert first_part(task) == checkpoint
            assert repo.progress(task).completed_parts == 2
            assert second.is_alive()
            return {
                "takeover_seconds": round(takeover, 2),
                "recovery_seconds": round(time.perf_counter() - start, 2),
                "checkpoint_reused": True,
                "republished": True,
            }


def run(client, queue):

    media = Path("agent/tests/fixtures/demo.mp4")
    body = {"username": "bench", "password": secrets.token_urlsafe(24)}
    client.post("/api/auth/register", json=body).raise_for_status()
    token = client.post("/api/auth/login", json=body).raise_for_status().json()["access_token"]
    client.headers["Authorization"] = "Bearer " + token
    cid = client.post("/api/conversations", json={"title": "测试"}).raise_for_status().json()["id"]
    repo = TaskRepository()
    tasks = []
    for i in range(8):
        result = (
            client.post(
                "/api/videos/upload",
                data={"conversation_id": cid},
                files={"file": (f"测试{i}.mp4", media.read_bytes(), "video/mp4")},
            )
            .raise_for_status()
            .json()
        )
        tid = UUID(result["task_id"])
        tasks.append(tid)
        # 只处理固定字幕样本，避免测试时调用外部 ASR。
        Path(repo.details(tid).media_path).with_suffix(".srt").write_bytes(
            media.with_suffix(".srt").read_bytes()
        )
    # 模拟一个领取成功、未确认就断开的消费者，额外重投一次同代任务。
    delivery, _, raw = queue.channel.basic_get(queue=mq.QUEUE, auto_ack=False)
    assert delivery and mq.TaskMessage.parse(raw).task_id == tasks[0]
    assert repo.claim(tasks[0], 1)
    queue.close()
    assert queue.publish(mq.TaskMessage(tasks[0], 1))
    started = time.perf_counter()
    with process() as one, process() as two:
        while not all(repo.details(t).status == "READY" for t in tasks):
            assert one.is_alive() and two.is_alive()
            if time.perf_counter() - started > 60:
                raise TimeoutError("任务未完成")
            time.sleep(0.1)
        elapsed = time.perf_counter() - started
        until(lambda: client.get("/ready").json().get("consumers") == 2)
        route = "/api/videos/" + result["video_id"] + "/progress"

        def check(_):
            start = time.perf_counter()
            r = client.get(route)
            assert r.raise_for_status().json()["progress"] == 1
            return 1000 * (time.perf_counter() - start)

        with ThreadPoolExecutor(8) as pool:
            start = time.perf_counter()
            timings = sorted(pool.map(check, range(120)))
            duration = time.perf_counter() - start
    with connection() as db:
        parts, segments, vectors = db.execute(
            "SELECT (SELECT count(*) FROM video_parts),(SELECT count(*) FROM video_segments),(SELECT count(*) FROM video_vectors)"
        ).fetchone()
    assert parts == len(tasks) and segments == vectors and vectors > 0
    assert queue.channel.queue_declare(queue=mq.QUEUE, passive=True).method.message_count == 0
    recovered = failover(client, cid, repo)
    print(
        json.dumps(
            {
                **recovered,
                "tasks": len(tasks),
                "seconds": round(elapsed, 2),
                "parts": parts,
                "segments": segments,
                "vectors": vectors,
                "concurrency": 8,
                "requests": len(timings),
                "rps": round(len(timings) / duration, 2),
                "p50_ms": round(timings[59], 2),
                "p95_ms": round(timings[ceil(0.95 * len(timings)) - 1], 2),
            }
        )
    )


def main(scenario=run):
    load_environment()
    hosts = {"localhost", "127.0.0.1", "::1"}
    dsn = os.getenv("VIDEOMIND_TEST_DSN") or database_dsn()
    if conninfo_to_dict(dsn).get("host") not in hosts or urlsplit(mq.rabbit_url()).hostname not in hosts:
        raise ValueError("只支持本机数据库和队列")
    with (
        isolated_database() as dsn,
        isolated_queue() as queue,
        TemporaryDirectory() as folder,
        patch.object(cache, "ROOT", Path(folder) / "cache"),
        patch.dict(
            os.environ,
            VIDEOMIND_POSTGRES_DSN=dsn,
            VIDEOMIND_UPLOAD_DIR=folder,
            VIDEOMIND_JWT_SECRET=secrets.token_urlsafe(48),
            VIDEOMIND_WORKER_CONCURRENCY="2",
            VIDEOMIND_QUEUE_SCAN_SECONDS="1",
        ),
        socket.socket() as sock,
        ThreadPoolExecutor(1) as executor,
    ):
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(create_app(None), access_log=False, log_level="error"))
        future = executor.submit(server.run, sockets=[sock])
        try:
            for _ in range(120):
                if server.started or future.done():
                    break
                time.sleep(0.1)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{sock.getsockname()[1]}", trust_env=False, timeout=15
            ) as client:
                scenario(client, queue)
        finally:
            server.should_exit = True
            future.result(timeout=20)


if __name__ == "__main__":
    main()
