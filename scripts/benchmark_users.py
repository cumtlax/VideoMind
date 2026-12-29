"""隔离多用户压测。真实 HTTP、队列和数据库，固定字幕与模拟模型。"""

import argparse
import json
import secrets
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx
from langchain_core.messages import AIMessage
from openai import RateLimitError
from videomind.service import ChatService
from videomind.storage.database import connection
from videomind.storage.repositories import TaskRepository
from videomind.workflow import queue as mq

from scripts.benchmark_web import main as isolated_server
from scripts.benchmark_web import process, until


class Provider:
    """用固定并发上限与耗时模拟模型。每次业务问答调用工具、生成答案、核验。"""

    def __init__(self):
        self.lock = Lock()
        self.active = self.peak = self.calls = self.overload = 0

    def respond(self, **kwargs):
        with self.lock:
            self.calls += 1
            if self.active >= 8:
                self.overload += 1
                response = httpx.Response(
                    429, request=httpx.Request("POST", "http://mock/")
                )
                raise RateLimitError("busy", response=response, body=None)
            self.active += 1
            self.peak = max(self.active, self.peak)
        try:
            time.sleep(0.12)
            return AIMessage(
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
                **kwargs,
            )
        finally:
            with self.lock:
                self.active -= 1

    def invoke(self, messages, **options):
        return self.respond(content='{"verdict":"supported"}')

    def bind_tools(self, tools):
        return Bound(self)


class Bound:
    def __init__(self, provider):
        self.provider = provider
        self.first = True

    def invoke(self, messages, **options):
        if self.first:
            self.first = False
            return self.provider.respond(
                content="",
                tool_calls=[
                    {
                        "name": "search_video",
                        "args": {"query": "空值"},
                        "id": uuid4().hex,
                    }
                ],
            )
        return self.provider.respond(
            content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}'
        )


def distribution(samples):
    data = sorted(samples)
    return {
        f"p{k}_ms": round(data[ceil(len(data) * k / 100) - 1] * 1000, 2)
        if data
        else None
        for k in (50, 95, 99)
    }


def benchmark(client, queue, out, levels, rounds):
    media = Path("agent/tests/fixtures/demo.mp4")
    results = []
    for n in levels:
        row = level(client, queue, media, n, rounds)
        results.append(row)
        out.write_text(json.dumps(results, indent=2), encoding="utf8")


def level(client, queue, media, n, rounds):
    def register(i):
        body = {"username": f"bench_{n}_{i}", "password": secrets.token_urlsafe(18)}
        client.post("/api/auth/register", json=body).raise_for_status()
        token = (
            client.post("/api/auth/login", json=body)
            .raise_for_status()
            .json()["access_token"]
        )
        headers = {"Authorization": "Bearer " + token}
        cid = (
            client.post("/api/conversations", json={"title": "测试"}, headers=headers)
            .raise_for_status()
            .json()["id"]
        )
        return headers, cid

    def upload(user):
        headers, cid = user
        start = time.perf_counter()

        def send():
            return (
                client.post(
                    "/api/videos/upload",
                    headers=headers,
                    data={"conversation_id": cid},
                    files={"file": ("demo.mp4", media.read_bytes(), "video/mp4")},
                )
                .raise_for_status()
                .json()
            )

        item = send()
        elapsed = time.perf_counter() - start
        assert send()["task_id"] == item["task_id"]
        tid = UUID(item["task_id"])
        Path(repo.details(tid).media_path).with_suffix(".srt").write_bytes(
            media.with_suffix(".srt").read_bytes()
        )
        return headers, cid, item["video_id"], tid, elapsed

    repo = TaskRepository()
    with ThreadPoolExecutor(n) as pool:
        users = list(pool.map(register, range(n)))
        tasks = list(pool.map(upload, users))
        ids = [x[3] for x in tasks]
        assert len(set(ids)) == n
        assert queue.publish(mq.TaskMessage(ids[0], 1))
        backlog = queue.channel.queue_declare(
            queue=mq.QUEUE, passive=True
        ).method.message_count
        started = time.perf_counter()
        with process() as worker:
            until(lambda: all(repo.details(t).status == "READY" for t in ids), 90)
            ready = time.perf_counter() - started
            assert worker.is_alive()
            with connection() as db:
                waits = [
                    float(r[0])
                    for r in db.execute(
                        "SELECT extract(epoch FROM started_at-created_at) FROM video_tasks WHERE id=ANY(%s)",
                        (ids,),
                    )
                ]
                counts = db.execute(
                    """SELECT count(distinct p.id),count(distinct s.id),count(v.id)
                FROM video_parts p JOIN video_segments s ON s.part_id=p.id
                JOIN video_vectors v ON v.segment_id=s.id WHERE p.task_id=ANY(%s)""",
                    (ids,),
                ).fetchone()
            assert counts == (n, 5 * n, 5 * n), counts
            provider = Provider()

            def ask(task, barrier):
                headers, cid, vid, _, _ = task
                barrier.wait(timeout=15)
                start = time.perf_counter()
                r = client.post(
                    f"/api/conversations/{cid}/messages",
                    headers=headers,
                    json={"content": "空值缓存多久？"},
                    timeout=40,
                )
                elapsed = time.perf_counter() - start
                valid = False
                if r.status_code == 200:
                    answer = r.json()
                    valid = "60" in answer["answer"] and bool(answer["evidence"])
                    assert all(ref["video_id"] == vid for ref in answer["evidence"])
                return elapsed, r.status_code, valid

            samples = []
            with patch.object(ChatService, "_ensure_model", return_value=provider):
                start = time.perf_counter()
                for _ in range(rounds):
                    barrier = Barrier(n)
                    samples.extend(pool.map(ask, tasks, [barrier] * n))
                duration = time.perf_counter() - start
            for i, (headers, cid, vid, _, _) in enumerate(tasks):
                if n > 1:
                    assert (
                        client.get(
                            f"/api/videos/{vid}", headers=tasks[i - 1][0]
                        ).status_code
                        == 404
                    )
                assert (
                    client.get(f"/api/videos/{vid}/progress", headers=headers).json()[
                        "progress"
                    ]
                    == 1
                )
        good = [dt for dt, _, ok in samples if ok]
        row = dict(
            users=n,
            requests=len(samples),
            valid=len(good),
            statuses=dict(Counter(s for _, s, _ in samples)),
            **distribution(good),
            seconds=round(duration, 3),
            valid_rps=round(len(good) / duration, 2),
            calls=provider.calls,
            peak=provider.peak,
            overload=provider.overload,
            ready_s=round(ready, 2),
            backlog=backlog,
            queue=distribution(waits),
            upload=distribution([x[-1] for x in tasks]),
            counts=counts,
        )
        print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 5, 10, 20])
    args = parser.parse_args()
    if (
        args.rounds < 1
        or not all(1 <= n <= 32 for n in args.levels)
        or len(set(args.levels)) != len(args.levels)
    ):
        parser.error("并发数须在 1–32 且不重复，轮数至少为 1")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    isolated_server(lambda c, q: benchmark(c, q, args.out, args.levels, args.rounds))


if __name__ == "__main__":
    main()
