"""临时数据库与临时缓存。真实 HTTP 路由和 Worker，队列投递与云端模型使用替身。"""

import json
import os
import secrets
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from videomind.config import load_environment
from videomind.service import ChatService
from videomind.storage import cache
from videomind.workflow import resume
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import TaskMessage
from videomind.workflow.worker import VideoWorker

from backend.main import create_app
from evaluation.e2e import ask, run_cases, summary
from evaluation.workspace import isolated_database


def _model():
    model = Mock()
    model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
    model.bind_tools.return_value.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_video_content",
                    "id": "r",
                    "args": {"segment_type": "ASR"},
                }
            ],
        ),
        AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}'),
    ]
    return model


def _run(client, folder, asr):
    account = {"username": "tester", "password": secrets.token_hex(16)}
    client.post("/api/auth/register", json=account).raise_for_status()
    jwt = (
        client.post("/api/auth/login", json=account)
        .raise_for_status()
        .json()["access_token"]
    )
    client.headers.update({"Authorization": "Bearer " + jwt})
    cid = (
        client.post("/api/conversations", json={"title": "隔离回归"})
        .raise_for_status()
        .json()["id"]
    )
    route = f"/api/conversations/{cid}/messages"
    clip = folder / "demo.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            "agent/tests/fixtures/demo.mp4",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=10",
            "-t",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(clip),
        ],
        check=True,
        timeout=20,
    )
    with clip.open("rb") as f:
        upload = (
            client.post(
                "/api/videos/upload",
                data={"conversation_id": cid},
                files={"file": ("demo.mp4", f, "video/mp4")},
            )
            .raise_for_status()
            .json()
        )
    video, task = upload["video_id"], upload["task_id"]
    body = {
        "content": "空值缓存多久？",
        "request_id": str(uuid4()),
        "video_id": video,
        "submitted_task_id": task,
    }
    start = perf_counter()
    waiting, receipt, _ = ask(client, route, body)
    if waiting["status"] != "WAITING_FOR_VIDEO":
        raise RuntimeError("没有成功登记待答问题")
    worker = VideoWorker(queue=Mock(), workflow=VideoWorkflow(indexer=False))
    delivery = TaskMessage(UUID(task), 1).body()
    worker.process(delivery)
    worker.process(delivery)
    resume.scan(lambda req: resume.answer(req, factory=_model))
    messages = client.get(route).raise_for_status().json()
    elapsed = round((perf_counter() - start) * 1000, 2)
    matched = [
        m
        for m in messages
        if m["turn_id"] == waiting["turn_id"] and m["role"] == "ASSISTANT"
    ]
    replay, _, _ = ask(client, route, body)
    if (
        len(matched) != 1
        or matched[0]["content"] != "空值缓存 60 秒。"
        or replay["answer"] != matched[0]["content"]
        or replay["turn_id"] != waiting["turn_id"]
        or asr.call_count != 1
    ):
        raise RuntimeError("续答、幂等或 ASR 请求次数异常")
    paper = {
        "cases": [
            {
                "id": "fact",
                "conversation_id": cid,
                "video_id": video,
                "task_id": task,
                "question": "空值缓存多久？",
                "expected": ["空值缓存 60 秒。"],
                "evidence": [{"video_id": video, "start_ms": 3000, "end_ms": 7000}],
            },
            {
                "id": "focus",
                "conversation_id": cid,
                "video_id": video,
                "question": "当前视频是哪个视频？",
                "expected": ["当前分析的是视频 1《demo》（00:00:10）。"],
            },
        ]
    }
    with patch.object(ChatService, "_ensure_model", return_value=_model()):
        rows = run_cases(client, paper, buffered=True)
    stats = next(
        iter(
            json.loads((cache.ROOT / "asr-usage.json").read_text(encoding="utf8"))[
                "months"
            ].values()
        )
    )
    return {
        "mode": "simulated",
        "asr_submitted_seconds": stats["post_seconds"],
        "summary": summary(rows, None),
        "rows": rows,
        "receipt_ms": receipt,
        "through_resume_ms": elapsed,
        "asr_requests": asr.call_count,
        "actual_cloud_cny": 0,
    }


def simulate():
    load_environment()
    response = httpx.Response(
        200,
        json={
            "output": {
                "sentence": {
                    "sentence_id": 0,
                    "begin_time": 3000,
                    "end_time": 7000,
                    "sentence_end": True,
                    "text": "空值缓存 60 秒。",
                }
            }
        },
    )
    with (
        TemporaryDirectory() as tmp,
        isolated_database() as dsn,
        patch.dict(
            os.environ,
            VIDEOMIND_POSTGRES_DSN=dsn,
            VIDEOMIND_JWT_SECRET=secrets.token_hex(32),
            VIDEOMIND_UPLOAD_DIR=str(Path(tmp) / "uploads"),
            DASHSCOPE_API_KEY="simulated",
            DASHSCOPE_VISION_ENABLED="false",
        ),
        patch.object(cache, "ROOT", Path(tmp) / "cache"),
        patch("videomind.workflow.tasks.TaskPublisher"),
        patch(
            "httpx.HTTPTransport.handle_request",
            side_effect=httpx.ConnectError("offline"),
        ),
        patch("httpx.post", return_value=response) as asr,
        TestClient(create_app(env_file=None)) as client,
    ):
        return _run(client, Path(tmp), asr)
