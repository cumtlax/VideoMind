"""真实 PostgreSQL 执行的接口测试。必须显式提供独立测试库。"""

import os
import secrets
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import jwt
from fastapi.testclient import TestClient
from videomind.core.runtime import Usage
from videomind.service import ChatReply, ChatService
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection, initialize
from videomind.storage.repositories import TaskRepository, UserRepository

from backend.auth import AuthSettings
from backend.main import create_app


class SettingsTests(unittest.TestCase):
    def test_missing_secret_fails_closed(self):
        with (
            patch.dict(os.environ, VIDEOMIND_JWT_SECRET=""),
            self.assertRaisesRegex(ValueError, "JWT_SECRET"),
        ):
            AuthSettings.load()

    def test_invalid_ttl(self):
        with (
            patch.dict(
                os.environ, VIDEOMIND_JWT_SECRET=secrets.token_urlsafe(48), VIDEOMIND_JWT_TTL_MINUTES="0"
            ),
            self.assertRaisesRegex(ValueError, "TTL_MINUTES"),
        ):
            AuthSettings.load()


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.secret = secrets.token_urlsafe(48)
        cls.enterClassContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="web_" + uuid4().hex,
                VIDEOMIND_JWT_SECRET=cls.secret,
                VIDEOMIND_JWT_TTL_MINUTES="30",
            )
        )
        initialize()
        cls.client = cls.enterClassContext(TestClient(create_app(env_file=None)))
        cls.password = secrets.token_urlsafe(18)
        cls.alice, cls.a = cls.signup("Alice")
        cls.bob, cls.b = cls.signup("Bob")

    @classmethod
    def signup(cls, name):
        body = {"username": name, "password": cls.password}
        result = cls.client.post("/api/auth/register", json=body)
        assert result.status_code == 201
        login = cls.client.post("/api/auth/login", json=body)
        assert login.status_code == 200
        return result.json(), {"Authorization": "Bearer " + login.json()["access_token"]}

    def create(self, headers, title="项目讨论"):
        r = self.client.post("/api/conversations", json={"title": title}, headers=headers)
        self.assertEqual(r.status_code, 201)
        return r.json()["id"]

    def test_reg_login_and_password_storage(self):
        self.assertEqual(set(self.alice), {"id", "username"})
        self.assertEqual(self.alice["username"], "alice")
        self.assertEqual(self.client.get("/api/auth/me", headers=self.a).json(), self.alice)
        with connection() as db:
            digests = [
                r[0] for r in db.execute("SELECT password_hash FROM users WHERE username IN ('alice','bob')")
            ]
        self.assertEqual(len(set(digests)), 2)
        self.assertTrue(all(h.startswith("$argon2id$") for h in digests))
        body = {"username": " ALICE ", "password": self.password}
        self.assertEqual(self.client.post("/api/auth/register", json=body).status_code, 409)
        r = self.client.post("/api/auth/login", json=body)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["Cache-Control"], "no-store")
        self.assertEqual(r.json()["expires_in"], 1800)
        self.assertNotIn(self.password, r.text)

    def test_duplicate_registration_is_atomic(self):
        body = {"username": "duplicate", "password": self.password}
        with ThreadPoolExecutor(max_workers=2) as pool:
            states = list(
                pool.map(lambda _: self.client.post("/api/auth/register", json=body).status_code, range(2))
            )
        self.assertEqual(sorted(states), [201, 409])

    def test_login_failure_consistent_and_validation_private(self):
        failures = []
        for name in ("alice", "nonexistent"):
            r = self.client.post("/api/auth/login", json={"username": name, "password": "incorrect-value"})
            self.assertEqual(r.status_code, 401)
            failures.append(r.json())
        self.assertEqual(*failures)
        for name, pw in (
            ("abc", "Pwd#61x"),
            ("ab", self.password),
            ("user", " " * 10),
            ("cli:root", self.password),
        ):
            r = self.client.post("/api/auth/register", json={"username": name, "password": pw})
            self.assertEqual(r.status_code, 422)
            self.assertNotIn(pw, r.text)
            for error in r.json()["detail"]:
                self.assertEqual(set(error), {"loc", "type"})

    def test_jwt_constraints(self):
        now = int(time.time())
        claims = {
            "sub": self.alice["id"],
            "iss": "videomind",
            "aud": "videomind-api",
            "iat": now - 10,
            "exp": now + 600,
            "jti": str(uuid4()),
        }
        invalid = ["not-a-token", jwt.encode(claims, secrets.token_urlsafe(48), algorithm="HS256")]
        for changes in (
            {"exp": now - 1},
            {"iat": now + 600},
            {"aud": "other"},
            {"iss": "other"},
            {"sub": str(uuid4())},
            {"sub": "invalid"},
        ):
            invalid.append(jwt.encode(claims | changes, self.secret, algorithm="HS256"))
        invalid.append(
            jwt.encode({k: v for k, v in claims.items() if k != "exp"}, self.secret, algorithm="HS256")
        )
        for token in invalid:
            r = self.client.get("/api/auth/me", headers={"Authorization": "Bearer " + token})
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.headers["WWW-Authenticate"], "Bearer")

    def test_all_resources_require_auth(self):
        url = "/api/conversations/" + str(uuid4())
        for method, route in (
            ("GET", "/api/auth/me"),
            ("GET", "/api/conversations"),
            ("POST", "/api/conversations"),
            ("GET", url),
            ("PATCH", url),
            ("DELETE", url),
            ("GET", url + "/messages"),
            ("GET", url + "/videos"),
        ):
            r = self.client.request(method, route, json={"title": "example"})
            self.assertEqual(r.status_code, 401)

    def test_conversation_ownership_and_crud(self):
        key = self.create(self.a)
        url = "/api/conversations/" + key
        r = self.client.post(
            "/api/conversations", headers=self.b, json={"title": "bad", "user_id": self.alice["id"]}
        )
        self.assertEqual(r.status_code, 422)
        for method, route in (
            ("GET", url),
            ("PATCH", url),
            ("DELETE", url),
            ("GET", url + "/messages"),
            ("GET", url + "/videos"),
        ):
            r = self.client.request(method, route, headers=self.b, json={"title": "bad"})
            self.assertEqual(r.status_code, 404)
            self.assertEqual(
                r.json(), self.client.get("/api/conversations/" + str(uuid4()), headers=self.b).json()
            )
        rows = self.client.get(
            "/api/conversations", headers=self.b, params={"user_id": self.alice["id"]}
        ).json()
        self.assertNotIn(key, [row["id"] for row in rows])
        self.assertEqual(self.client.get(url, headers=self.a).json()["title"], "项目讨论")
        self.assertEqual(
            self.client.patch(url, headers=self.a, json={"title": "新标题"}).json()["title"], "新标题"
        )
        self.assertEqual(self.client.delete(url, headers=self.a).status_code, 204)
        self.assertEqual(self.client.get(url, headers=self.a).status_code, 404)

    def test_history_video_memory_and_same_source_isolation(self):
        a, b, a2 = self.create(self.a), self.create(self.b), self.create(self.a)
        repo = TaskRepository()
        origin = "https://example.org/video"
        va, ta, _ = repo.register(UUID(a), origin, "ONLINE", "Alice视频", "first")
        vb, tb, _ = repo.register(UUID(b), origin, "ONLINE", "Bob视频", "second")
        self.assertNotEqual(va, vb)
        self.assertNotEqual(ta, tb)
        self.assertEqual(repo.register(UUID(a2), origin, "ONLINE", "same", "second")[0], va)
        db = MemoryStore(UUID(a))
        db.save(va, "私有问题", "私有回答", [], artifacts=[{"file": "private/file.md"}])
        for key, headers, label in [(a, self.a, "Alice视频"), (b, self.b, "Bob视频")]:
            url = f"/api/conversations/{key}"
            (video,) = self.client.get(url + "/videos", headers=headers).json()
            self.assertEqual(video["title"], label)
            self.assertNotIn("source", video)
            self.assertNotIn("media_path", video)
            messages = self.client.get(url + "/messages", headers=headers).json()
            self.assertEqual([m["content"] for m in messages], ["私有问题", "私有回答"] if key == a else [])
            self.assertNotIn("private/file.md", str(messages))
        self.assertEqual(self.client.get(f"/api/conversations/{a}/messages", headers=self.b).status_code, 404)
        self.assertEqual(ChatService(UUID(b)).history(), [])
        self.assertEqual(ChatService(UUID(a2)).history(), [])
        self.assertEqual(repo.videos_for_conversation(UUID(a), owner=UUID(self.bob["id"])), [])
        self.assertEqual(self.client.delete(f"/api/conversations/{a}", headers=self.b).status_code, 404)
        self.assertEqual(len(db.turns()), 1)

    def test_delete_only_removes_the_selected_history(self):
        a, b = self.create(self.a), self.create(self.b)
        for key in (a, b):
            MemoryStore(UUID(key)).save(None, "测试问题", "历史回答", [])
        self.assertEqual(self.client.delete("/api/conversations/" + a, headers=self.a).status_code, 204)
        self.assertEqual(MemoryStore(UUID(a)).turns(), [])
        self.assertEqual(len(MemoryStore(UUID(b)).turns()), 1)

    def test_cli_user_cannot_be_claimed(self):
        chat = ChatService.open("cli:alice", "Alice")
        self.assertNotEqual(str(UserRepository().get_or_create("cli:alice")), self.alice["id"])
        token = self.client.app.state.auth.issue(UserRepository().get_or_create("cli:alice"))
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": "Bearer " + token}).status_code, 401
        )
        url = "/api/conversations/" + str(chat.conversation_id)
        self.assertEqual(self.client.get(url, headers=self.a).status_code, 404)
        initialize()
        self.assertEqual(ChatService.open("cli:alice", "Alice").conversation_id, chat.conversation_id)

    def test_upload_url_progress_and_ownership(self):
        conversation = self.create(self.a, "视频任务")
        other_conversation = self.create(self.b, "其他账户")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, VIDEOMIND_UPLOAD_DIR=folder, VIDEOMIND_UPLOAD_MAX_MB="1"),
        ):
            with patch("videomind.workflow.tasks.TaskPublisher") as publisher:
                publisher.return_value.submit.return_value = True

                uploaded = self.client.post(
                    "/api/videos/upload",
                    headers=self.a,
                    data={"conversation_id": conversation},
                    files={"file": ("redis.mp4", b"fake-video", "video/mp4")},
                )
                self.assertEqual(uploaded.status_code, 201, uploaded.text)
                record = uploaded.json()
                self.assertEqual(record["source_type"], "LOCAL")
                self.assertEqual(record["status"], "PENDING")
                self.assertEqual(record["progress"], 0.0)
                stored = list(Path(folder).glob("*.mp4"))
                self.assertEqual(len(stored), 1)
                self.assertEqual(stored[0].read_bytes(), b"fake-video")

                linked = self.client.get("/api/videos/" + record["video_id"], headers=self.a)
                self.assertEqual(linked.status_code, 200)
                progress = self.client.get("/api/videos/" + record["video_id"] + "/progress", headers=self.a)
                self.assertEqual(progress.status_code, 200)
                self.assertEqual(progress.json()["task_id"], record["task_id"])

                online = self.client.post(
                    "/api/videos/url",
                    headers=self.a,
                    json={
                        "conversation_id": conversation,
                        "url": "https://www.bilibili.com/video/BV1xG4y1F7nC?spm_id_from=bad",
                    },
                )
                self.assertEqual(online.status_code, 201, online.text)
                self.assertEqual(online.json()["source_type"], "ONLINE")
                self.assertEqual(online.json()["status"], "PENDING")

                listing = self.client.get("/api/videos", headers=self.a)
                self.assertEqual(listing.status_code, 200)
                listed_ids = {row["video_id"] for row in listing.json()}
                self.assertTrue({record["video_id"], online.json()["video_id"]} <= listed_ids)

            self.assertEqual(
                self.client.get("/api/videos/" + record["video_id"], headers=self.b).status_code, 404
            )
            self.assertEqual(
                self.client.post(
                    "/api/videos/url",
                    headers=self.b,
                    json={
                        "conversation_id": conversation,
                        "url": "https://example.org/video",
                    },
                ).status_code,
                404,
            )
            self.assertEqual(
                self.client.get(
                    "/api/conversations/" + other_conversation + "/videos", headers=self.b
                ).status_code,
                200,
            )

    def test_link_reuse_and_cancellation_are_bound_to_the_requested_task(self):
        first, second = self.create(self.a), self.create(self.a)

        def submit(cid):
            response = self.client.post(
                "/api/videos/url",
                headers=self.a,
                json={"conversation_id": cid, "url": "https://youtu.be/oBt53YbR9Kk"},
            )
            self.assertEqual(response.status_code, 201, response.text)
            return response.json()

        with patch("videomind.workflow.tasks.TaskPublisher") as publisher:
            a, b, again = submit(first), submit(second), submit(first)
            self.assertEqual(publisher.return_value.submit.call_count, 2)
        self.assertEqual(a["video_id"], b["video_id"])
        self.assertNotEqual(a["task_id"], b["task_id"])
        self.assertEqual(again["task_id"], a["task_id"])
        url = "/api/videos/" + a["video_id"]
        params = {"task_id": a["task_id"]}
        self.assertEqual(
            self.client.get(url + "/progress", headers=self.a, params=params).json()["task_id"], a["task_id"]
        )
        self.assertEqual(self.client.delete(url, headers=self.b, params=params).status_code, 404)
        self.assertEqual(self.client.delete(url, headers=self.a, params=params).status_code, 204)
        self.assertEqual(self.client.get(url, headers=self.a, params=params).json()["status"], "CANCELLED")
        self.assertEqual(self.client.get(url, headers=self.a).json()["status"], "PENDING")

    def test_upload_rejects_bad_type_and_size(self):
        conversation = self.create(self.a, "上传校验")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, VIDEOMIND_UPLOAD_DIR=folder, VIDEOMIND_UPLOAD_MAX_MB="1"),
        ):
            bad = self.client.post(
                "/api/videos/upload",
                headers=self.a,
                data={"conversation_id": conversation},
                files={"file": ("notes.txt", b"not-video", "text/plain")},
            )
            self.assertEqual(bad.status_code, 400)
            self.assertEqual(list(Path(folder).iterdir()), [])

            empty = self.client.post(
                "/api/videos/upload",
                headers=self.a,
                data={"conversation_id": conversation},
                files={"file": ("empty.mp4", b"", "video/mp4")},
            )
            self.assertEqual(empty.status_code, 400)
            self.assertEqual(list(Path(folder).iterdir()), [])

            too_large = self.client.post(
                "/api/videos/upload",
                headers=self.a,
                data={"conversation_id": conversation},
                files={"file": ("large.mp4", b"x" * (1024 * 1024 + 1), "video/mp4")},
            )
            self.assertEqual(too_large.status_code, 400)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_pending_video_can_be_cancelled_only_by_owner(self):
        conversation = self.create(self.a, "取消任务")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VIDEOMIND_UPLOAD_DIR=folder):
            with patch("videomind.workflow.tasks.TaskPublisher") as publisher:
                publisher.return_value.submit.return_value = True
                response = self.client.post(
                    "/api/videos/upload",
                    headers=self.a,
                    data={"conversation_id": conversation},
                    files={"file": ("cancel.mp4", b"fake", "video/mp4")},
                )
            video_id = response.json()["video_id"]
            self.assertEqual(self.client.delete("/api/videos/" + video_id, headers=self.b).status_code, 404)
            self.assertEqual(self.client.delete("/api/videos/" + video_id, headers=self.a).status_code, 204)
            self.assertEqual(
                self.client.get("/api/videos/" + video_id, headers=self.a).json()["status"], "CANCELLED"
            )

    def test_web_chat_returns_structured_reply_and_saves_history(self):
        conversation = self.create(self.a, "问答")
        reply = ChatReply(
            uuid4(),
            "Redis 使用空值缓存。",
            Usage(calls=1, measured=1, inputs=12, outputs=5),
            evidence=[{"video_id": str(uuid4()), "start_ms": 3000}],
        )
        with patch("backend.chat.ChatService") as service:

            def answer(_question):
                turn = MemoryStore(UUID(conversation)).save(None, _question, reply.text, [])
                return ChatReply(turn, reply.text, reply.usage, reply.evidence)

            service.return_value.ask.side_effect = answer
            response = self.client.post(
                f"/api/conversations/{conversation}/messages",
                headers=self.a,
                json={"content": "视频中如何处理缓存穿透？"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["answer"], reply.text)
        self.assertEqual(body["status"], "COMPLETED")
        self.assertEqual(body["usage"]["total_tokens"], 17)
        service.return_value.ask.assert_called_once_with("视频中如何处理缓存穿透？")

        messages = self.client.get(f"/api/conversations/{conversation}/messages", headers=self.a)
        self.assertEqual(
            [item["content"] for item in messages.json()], ["视频中如何处理缓存穿透？", reply.text]
        )
        self.assertEqual(
            self.client.post(
                f"/api/conversations/{conversation}/messages",
                headers=self.b,
                json={"content": "越权问题"},
            ).status_code,
            404,
        )

    def test_chat_wait_receipt_and_sse_reconnect_cursor(self):
        conversation = self.create(self.a, "SSE")
        with patch("backend.chat.ChatService") as service:
            service.return_value.ask.return_value = ChatReply(
                uuid4(), "资料尚未完成", Usage(), wait_status="WAITING_FOR_VIDEO"
            )
            waiting = self.client.post(
                f"/api/conversations/{conversation}/messages",
                headers=self.a,
                json={"content": "概括整部视频"},
            )
        self.assertEqual(waiting.status_code, 200)
        self.assertEqual(waiting.json()["status"], "WAITING_FOR_VIDEO")

        # 用同一会话的持久消息模拟后台完成，SSE 从旧游标恢复，不依赖内存状态。
        store = MemoryStore(UUID(conversation))
        turn = store.save(None, "后台问题", "后台回答", [])
        old = "1970-01-01T00:00:00+00:00|00000000-0000-0000-0000-000000000000"
        with self.client.stream(
            "GET",
            f"/api/conversations/{conversation}/events?timeout=1",
            headers={**self.a, "Last-Event-ID": old},
        ) as response:
            self.assertEqual(response.status_code, 200)
            payload = response.read().decode()
        self.assertIn("event: connected", payload)
        self.assertIn("event: message.completed", payload)
        self.assertIn("后台回答", payload)
        self.assertIn(str(turn), payload)

        self.assertEqual(
            self.client.get(f"/api/conversations/{conversation}/events", headers=self.b).status_code, 404
        )

    def test_media_permissions_range_and_selection(self):
        key = self.create(self.a)
        other = self.create(self.a)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, VIDEOMIND_UPLOAD_DIR=folder):
            path = Path(folder) / "movie.mp4"
            path.write_bytes(b"abcdefgh")
            repo = TaskRepository()
            vid, _, _ = repo.register(UUID(key), str(path), "LOCAL", "sample", "demo")
            repo.register(
                UUID(key), "https://www.youtube.com/watch?v=abc01234567", "ONLINE", "online", "demo"
            )
            base = f"/api/media/{key}/{vid}"
            self.assertEqual(self.client.post(base + "/play", headers=self.b).status_code, 404)
            self.assertEqual(self.client.post(base + "/select", headers=self.b).status_code, 404)
            self.assertEqual(self.client.post(base + "/select", headers=self.a).status_code, 200)
            self.assertEqual(self.client.post(base + "/play", headers=self.a).json(), {"external": None})
            response = self.client.get(base + "/stream", headers={"Range": "bytes=2-4"})
            self.assertEqual(response.status_code, 206)
            self.assertEqual(response.content, b"cde")
            self.assertEqual(self.client.get(f"/api/media/{other}/{vid}/stream").status_code, 404)
            self.client.delete("/api/media/session")
            self.assertEqual(self.client.get(base + "/stream").status_code, 401)
            denied = Path(folder).parent / "not-upload.mp4"
            v2, _, _ = repo.register(UUID(key), str(denied), "LOCAL", "hidden", "demo")
            self.client.post(base + "/play", headers=self.a)
            self.assertEqual(self.client.get(f"/api/media/{key}/{v2}/stream").status_code, 404)

    def test_generated_files_are_bound_to_turn_and_owner(self):
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage
        from videomind.generation.demo import generate_demo
        from videomind.generation.overview import write_note

        key = self.create(self.a)
        store = MemoryStore(UUID(key))
        with tempfile.TemporaryDirectory() as tmp, patch("backend.media.OUTPUTS", Path(tmp)):
            demo = generate_demo("二分查找", model=None, cues=[], output_dir=Path(tmp) / "demos")
            model = Mock()
            model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
            note = write_note(
                model,
                "笔记",
                Path(tmp) / "notes",
                "查找",
                "笔记",
                "使用二分查找",
                [{"type": "ASR", "start_ms": 3000, "excerpt": "使用二分查找"}],
            )
            turn = store.save(
                None, "生成", "已生成 " + str(demo), [], artifacts=[{"file": str(f)} for f in (demo, note)]
            )
            url = f"/api/conversations/{key}/messages"
            res = self.client.get(url, headers=self.a)
            self.assertNotIn(str(tmp), res.text)
            self.assertEqual(res.json()[-1]["files"], [demo.name, note.name])
            for f in (demo, note):
                route = f"/api/media/{key}/files/{turn}/{f.name}"
                self.assertEqual(self.client.get(route, headers=self.b).status_code, 404)
                res = self.client.get(route, headers=self.a)
                self.assertEqual(res.content, f.read_bytes())
                self.assertIn("text/plain", res.headers["content-type"])
            other = self.create(self.a)
            self.assertEqual(
                self.client.get(f"/api/media/{other}/files/{turn}/{demo.name}", headers=self.a).status_code,
                404,
            )

    def test_concurrent_question_is_rejected_without_duplication(self):
        from videomind.storage import cache

        key = self.create(self.a)
        with cache.lock("chat-" + key):
            r = self.client.post(
                f"/api/conversations/{key}/messages", headers=self.a, json={"content": "test"}
            )
        self.assertEqual(r.status_code, 409)
        self.assertFalse(MemoryStore(UUID(key)).turns())

    def test_chat_generates_and_restores_note_and_demo(self):
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage
        from videomind.context.session import ToolContext
        from videomind.workflow.pipeline import VideoWorkflow

        key = self.create(self.a)
        fixture = Path("agent/tests/fixtures/demo.srt").resolve()
        vid, task, _ = TaskRepository().register(UUID(key), str(fixture), "LOCAL", "缓存", "fixture")
        VideoWorkflow(indexer=False).run(fixture, video_id=vid, task_id=task)

        def tool(name, **args):
            return AIMessage(content="", tool_calls=[{"id": uuid4().hex, "name": name, "args": args}])

        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            tool("get_video_content", start_ms=3000, end_ms=7000),
            tool("create_output", type="note", content="空值缓存 60 秒。"),
            AIMessage(content=""),
            tool("create_output", type="demo"),
            AIMessage(content=""),
        ]
        model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
        route = f"/api/conversations/{key}/messages"
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("backend.media.OUTPUTS", Path(folder)),
            patch.object(ChatService, "_ensure_model", return_value=model),
            patch.object(
                ChatService,
                "context",
                side_effect=lambda: ToolContext(UUID(key), vid, output_dir=Path(folder)),
            ),
        ):
            for question, suffix in [("生成笔记", ".md"), ("演示二分查找", ".html")]:
                result = self.client.post(route, headers=self.a, json={"content": question})
                self.assertEqual(result.status_code, 200, result.text)
                reply = result.json()
                self.assertNotIn(folder, reply["answer"])
                saved = self.client.get(route, headers=self.a).json()[-1]
                self.assertEqual(saved["files"], reply["files"])
                self.assertEqual(reply["turn_id"], saved["turn_id"])
                (name,) = saved["files"]
                self.assertTrue(name.endswith(suffix))
                link = f"/api/media/{key}/files/{reply['turn_id']}/{name}"
                self.assertEqual(self.client.get(link, headers=self.a).status_code, 200)
                if suffix == ".md":
                    self.assertEqual(saved["evidence"][0]["start_ms"], 3000)

    def test_readiness_requires_consumers_and_coordinator(self):
        with (
            patch("backend.main.coordinator_online") as leader,
            patch("backend.main.consumer_count") as count,
        ):
            for active, consumers, expected in [(False, 1, 503), (True, 0, 503), (True, 2, 200)]:
                leader.return_value = active
                count.return_value = consumers
                self.assertEqual(self.client.get("/ready").status_code, expected)
            count.side_effect = OSError("private")
            r = self.client.get("/ready")
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("private", r.text)
            self.assertEqual(self.client.get("/health").status_code, 200)
