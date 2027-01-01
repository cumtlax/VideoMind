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
from videomind.runtime.model import Usage
from videomind.service import ChatReply, ChatService
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import connection, initialize
from videomind.storage.repositories import TaskRepository, UserRepository

from backend.core.security import AuthSettings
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

    def setUp(self):
        # 共享数据库和登录账号，每个测试使用独立的限流窗口。
        from backend.core.admission import Admission
        self.enterContext(patch.object(self.client.app.state, "admission", Admission()))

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

    def test_short_password_registration_and_login(self):
        body = {"username": "shortpass", "password": "1"}
        self.assertEqual(self.client.post("/api/auth/register", json=body).status_code, 201)
        self.assertEqual(self.client.post("/api/auth/login", json=body).status_code, 200)
        self.assertEqual(self.client.post("/api/auth/login", json={**body, "password": "2"}).status_code, 401)
        self.assertEqual(
            self.client.post("/api/auth/register", json={"username": "blank", "password": ""}).status_code,
            422,
        )

    def test_login_failure_consistent_and_validation_private(self):
        failures = []
        for name in ("alice", "nonexistent"):
            r = self.client.post("/api/auth/login", json={"username": name, "password": "incorrect-value"})
            self.assertEqual(r.status_code, 401)
            failures.append(r.json())
        self.assertEqual(*failures)
        for name, pw in (
            ("ab", self.password),
            ("user", " " * 10),
            ("eval:root", self.password),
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
        db.save(va, "私有问题", "私有回答", [], artifacts=[{"internal": "private/trace.json"}])
        for key, headers, label in [(a, self.a, "Alice视频"), (b, self.b, "Bob视频")]:
            url = f"/api/conversations/{key}"
            (video,) = self.client.get(url + "/videos", headers=headers).json()
            self.assertEqual(video["title"], label)
            self.assertEqual(video["source"], origin)
            self.assertNotIn("media_path", video)
            messages = self.client.get(url + "/messages", headers=headers).json()
            self.assertEqual([m["content"] for m in messages], ["私有问题", "私有回答"] if key == a else [])
            self.assertNotIn("private/trace.json", str(messages))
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

    def cleanup_paths(self):
        from videomind.storage import cache

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(os.environ, VIDEOMIND_UPLOAD_DIR=str(root / "uploads"))
        )
        self.enterContext(patch.object(cache, "ROOT", root / "cache"))
        self.enterContext(patch("videomind.workflow.tasks.TaskPublisher"))
        return root

    def upload_for_cleanup(self, key):
        res = self.client.post(
            "/api/videos/upload",
            headers=self.a,
            data={"conversation_id": key},
            files={"file": ("lecture.mp4", b"owned-upload", "video/mp4")},
        )
        self.assertEqual(res.status_code, 201, res.text)
        return UUID(res.json()["video_id"]), UUID(res.json()["task_id"])

    def test_shared_media_cleanup_and_last_reference(self):
        from videomind.storage import cache
        from videomind.storage.repositories import PartRepository, SegmentRepository

        root = self.cleanup_paths()
        first, second = self.create(self.a), self.create(self.a)
        vid, t1 = self.upload_for_cleanup(first)
        other, t2 = self.upload_for_cleanup(second)
        self.assertEqual(vid, other)
        (copy,) = (root / "uploads").glob("*.mp4")
        key = cache.local_key(copy)
        frame = cache.folder("frames", key) / "frame-10.jpg"
        frame.write_bytes(b"frame")
        cache.summary_draft(vid, "test", "data")
        MemoryStore(UUID(first)).save(vid, "question", "answer", [])
        for task in (t1, t2):
            part = PartRepository().create(task, vid, 0, 0, 1000, status="READY")
            sid = SegmentRepository().create(vid, "ASR", 0, 1000, "text", part_id=part)
            with connection() as db:
                db.execute(
                    """INSERT INTO video_vectors(id,segment_id,model,dimensions,content_hash,embedding)
                              VALUES(%s,%s,'mock',2,'hash','[1,0]')""",
                    (uuid4(), sid),
                )

        url = "/api/conversations/"
        self.assertEqual(
            self.client.delete(url + first, headers=self.b).status_code, 404
        )
        self.assertEqual(
            self.client.delete(url + first, headers=self.a).status_code, 204
        )
        self.assertTrue(copy.exists() and frame.exists())
        self.assertIsNone(TaskRepository().details(t1))
        self.assertIsNotNone(TaskRepository().details(t2))
        with connection() as db:
            self.assertEqual(
                db.execute(
                    """SELECT count(*) FROM video_segments s
                JOIN video_vectors v ON v.segment_id=s.id WHERE s.video_id=%s""",
                    (vid,),
                ).fetchone()[0],
                1,
            )
        self.assertEqual(
            self.client.delete(url + second, headers=self.a).status_code, 204
        )
        self.assertFalse(copy.exists() or frame.exists())
        self.assertFalse((cache.ROOT / "videos" / cache.digest(str(vid))).exists())
        self.assertNotIn(key, cache.usage())
        with connection() as db:
            self.assertIsNone(
                db.execute("SELECT id FROM videos WHERE id=%s", (vid,)).fetchone()
            )
            self.assertIsNone(
                db.execute(
                    "SELECT id FROM video_vectors WHERE segment_id=%s", (sid,)
                ).fetchone()
            )

    def test_busy_worker_cleanup_retry_and_late_delivery(self):
        from videomind.storage import cache, cleanup
        from videomind.workflow.queue import TaskMessage
        from videomind.workflow.worker import VideoWorker

        root = self.cleanup_paths()
        key = self.create(self.a)
        _, task = self.upload_for_cleanup(key)
        (path,) = (root / "uploads").glob("*.mp4")
        with cache.lock(f"task-{task}"):
            self.assertEqual(
                self.client.delete(
                    "/api/conversations/" + key, headers=self.a
                ).status_code,
                204,
            )
            self.assertTrue(path.exists())
            self.assertIsNone(TaskRepository().details(task))
        cleanup.drain_cleanup(UUID(key))
        self.assertFalse(path.exists())
        self.assertTrue(
            VideoWorker(queue=object()).process(TaskMessage(task, 1).body())
        )
        with connection() as db:
            self.assertIsNone(
                db.execute(
                    "SELECT 1 FROM file_cleanup WHERE conversation_id=%s", (key,)
                ).fetchone()
            )

    def test_cleanup_never_removes_original_or_unmanaged_paths(self):
        root = self.cleanup_paths()
        cid = UUID(self.create(self.a))
        (root / "uploads").mkdir()
        outside = root / f"{uuid4().hex}.mp4"
        personal = root / "uploads" / "family.mp4"
        for path in (outside, personal):
            path.write_bytes(b"original")
        for path in (outside, personal):
            TaskRepository().register(cid, str(path), "LOCAL", path.stem, "test")
        self.assertEqual(
            self.client.delete(f"/api/conversations/{cid}", headers=self.a).status_code,
            204,
        )
        for path in (outside, personal):
            self.assertEqual(path.read_bytes(), b"original")

    def test_online_cache_shared_between_owners(self):
        from videomind.storage import cache

        self.cleanup_paths()
        first, second = self.create(self.a), self.create(self.b)
        url = "https://www.youtube.com/watch?v=" + uuid4().hex[:11]
        for key in (first, second):
            TaskRepository().register(UUID(key), url, "ONLINE", "online", "test")
        cached = cache.folder("sources", cache.digest(url)) / "captions-en.srt"
        cached.write_text("subtitle")
        for key, auth, keep in [(first, self.a, True), (second, self.b, False)]:
            self.assertEqual(
                self.client.delete(
                    "/api/conversations/" + key, headers=auth
                ).status_code,
                204,
            )
            self.assertEqual(cached.exists(), keep)

    def test_parse_time_agrees_across_views(self):
        self.cleanup_paths()
        cid = self.create(self.a)
        video, task = self.upload_for_cleanup(cid)
        for status, expected in [("PENDING", None), ("PROCESSING", None), ("PAUSED", 1250), ("READY", 3000)]:
            with self.subTest(status=status), connection() as db:
                db.execute("""UPDATE video_tasks SET status=%s,
                    started_at=CASE WHEN %s::text='PENDING' THEN NULL ELSE now() END,
                    finished_at=CASE WHEN %s::text='READY' THEN now()+interval '3 seconds' END,
                    updated_at=now()+interval '1250 milliseconds' WHERE id=%s""", (status, status, status, task))
            detail = self.client.get(f"/api/videos/{video}", headers=self.a).json()
            listing = self.client.get("/api/videos", headers=self.a).json()
            chat = self.client.get(f"/api/conversations/{cid}/videos", headers=self.a).json()
            item = next(row for row in listing if row["video_id"] == str(video))
            self.assertEqual([row["parse_ms"] for row in (detail, item, chat[0])], [expected] * 3)

    def test_cleanup_rollback_keeps_media_and_conversation(self):
        root = self.cleanup_paths()
        key = self.create(self.a)
        video, task = self.upload_for_cleanup(key)
        (path,) = (root / "uploads").glob("*.mp4")
        # 强制清理清单写入失败，不能提前移除文件或提交部分删除。
        with connection() as db:
            db.execute(
                "INSERT INTO file_cleanup(conversation_id,owner_id,payload) VALUES(%s,%s,'{}')",
                (key, self.alice["id"]),
            )
        try:
            self.assertEqual(
                self.client.delete(
                    "/api/conversations/" + key, headers=self.a
                ).status_code,
                503,
            )
            self.assertTrue(path.is_file())
            self.assertEqual(TaskRepository().details(task).video_id, video)
            self.assertEqual(
                self.client.get(
                    "/api/conversations/" + key, headers=self.a
                ).status_code,
                200,
            )
        finally:
            with connection() as db:
                db.execute("DELETE FROM file_cleanup WHERE conversation_id=%s", (key,))

    def test_reupload_during_deferred_cleanup(self):
        from videomind.storage import cache, cleanup

        root = self.cleanup_paths()
        old, new = self.create(self.a), self.create(self.a)
        _, task = self.upload_for_cleanup(old)
        (path,) = (root / "uploads").glob("*.mp4")
        with cache.lock(f"task-{task}"):
            self.assertEqual(
                self.client.delete(
                    "/api/conversations/" + old, headers=self.a
                ).status_code,
                204,
            )
        self.upload_for_cleanup(new)
        cleanup.drain_cleanup(UUID(old))
        self.assertTrue(path.exists())
        self.assertEqual(
            self.client.delete("/api/conversations/" + new, headers=self.a).status_code,
            204,
        )
        self.assertFalse(path.exists())

    def test_delete_during_chat_is_not_partial(self):
        from videomind.storage import cache

        self.cleanup_paths()
        cid = self.create(self.a)
        url = "/api/conversations/" + cid
        for kind in ("chat", "reply"):
            with cache.lock(f"{kind}-{cid}"):
                self.assertEqual(
                    self.client.delete(url, headers=self.a).status_code, 409
                )
                self.assertEqual(self.client.get(url, headers=self.a).status_code, 200)

    def test_parallel_deletes_cleanup_one_shared_copy(self):
        from videomind.storage.accounts import Workspace

        root = self.cleanup_paths()
        first, second = self.create(self.a), self.create(self.a)
        vid, _ = self.upload_for_cleanup(first)
        self.upload_for_cleanup(second)
        space = Workspace(UUID(self.alice["id"]))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(space.delete, UUID(key)) for key in (first, second)]
            self.assertTrue(all(f.result(timeout=8) for f in futures))
        self.assertFalse(list((root / "uploads").glob("*.mp4")))
        with connection() as db:
            self.assertIsNone(
                db.execute("SELECT id FROM videos WHERE id=%s", (vid,)).fetchone()
            )

    def test_cleanup_rejects_symlink_and_preserves_unrecognized_cache(self):
        from videomind.storage import cache, cleanup

        root = self.cleanup_paths()
        uploads = root / "uploads"
        uploads.mkdir()
        original = root / "original.mp4"
        original.write_bytes(b"original")
        name = uploads / f"{uuid4().hex}.mp4"
        try:
            name.symlink_to(original)
        except OSError:
            # Windows 未启用开发者模式时，模拟文件系统报告的链接标志。
            name.write_bytes(b"original")
            with patch.object(Path, "is_symlink", return_value=True):
                cleanup._unlink(name, uploads, cleanup.UPLOAD)
        else:
            cleanup._unlink(name, uploads, cleanup.UPLOAD)
        self.assertTrue(name.exists())
        self.assertEqual(original.read_bytes(), b"original")
        key = cache.digest("unmanaged")
        unknown = cache.folder("videos", key) / "personal.txt"
        unknown.write_text("keep")
        with self.assertRaises(ValueError):
            cache.purge_keys({key})
        self.assertTrue(unknown.is_file())

    def test_evaluation_user_cannot_be_claimed(self):
        chat = ChatService.open("eval:alice", "Alice")
        self.assertNotEqual(str(UserRepository().get_or_create("eval:alice")), self.alice["id"])
        token = self.client.app.state.auth.issue(UserRepository().get_or_create("eval:alice"))
        self.assertEqual(
            self.client.get("/api/auth/me", headers={"Authorization": "Bearer " + token}).status_code, 401
        )
        url = "/api/conversations/" + str(chat.conversation_id)
        self.assertEqual(self.client.get(url, headers=self.a).status_code, 404)
        initialize()
        self.assertEqual(ChatService.open("eval:alice", "Alice").conversation_id, chat.conversation_id)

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
                repeated = self.client.post(
                    "/api/videos/upload", headers=self.a, data={"conversation_id": conversation},
                    files={"file": ("renamed.mp4", b"fake-video", "video/mp4")},
                )
                self.assertEqual(repeated.json()["task_id"], record["task_id"])
                self.assertEqual(list(Path(folder).glob("*.mp4")), stored)
                independent = self.client.post(
                    "/api/videos/upload",
                    headers=self.b,
                    data={"conversation_id": other_conversation},
                    files={"file": ("same.mp4", b"fake-video", "video/mp4")},
                )
                self.assertEqual(independent.status_code, 201)
                self.assertNotEqual(independent.json()["video_id"], record["video_id"])
                self.assertEqual(len(list(Path(folder).glob("*.mp4"))), 2)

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
                listing = self.client.get(f"/api/conversations/{conversation}/videos", headers=self.a)
                self.assertEqual(listing.json()[-1]["bili_page"], 1)

                route = f"/api/conversations/{conversation}/messages"
                history = self.client.get(route, headers=self.a).json()
                self.assertEqual([m["upload"] for m in history], ["LOCAL", "LOCAL", "ONLINE"])
                self.assertEqual([m["content"] for m in history], [
                    "redis.mp4", "renamed.mp4", "https://www.bilibili.com/video/BV1xG4y1F7nC?p=1",
                ])
                self.assertEqual(history[0]["task_ids"], [record["task_id"]])
                self.assertEqual(history[2]["trace_id"], online.headers["X-Trace-ID"])
                self.assertEqual(history[2]["upload_status"], "PENDING")
                self.assertTrue(all(m["role"] == "USER" and not m["tools"] for m in history))
                self.assertNotIn(str(stored[0]), str(history))
                self.assertEqual(self.client.get(route, headers=self.b).status_code, 404)
                self.assertEqual(self.client.get(route + "?limit=1&offset=1", headers=self.a).json(), history[1:2])
                self.assertEqual(ChatService(UUID(conversation)).history(), [])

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

    def test_old_web_task_shows_source_without_path_or_memory(self):
        from videomind.runtime.observability import trace

        cid = UUID(self.create(self.a))
        repo = TaskRepository()
        legacy = "https://www.youtube.com/watch?v=oBt53YbR9Kk"
        bili = "https://www.bilibili.com/video/BV1xG4y1F7nC?p=2"
        with trace():
            repo.register(cid, "private/path/file.mp4", "LOCAL", "讲座", "old")
            repo.register(cid, legacy, "ONLINE", "视频", "old")
            repo.register(cid, bili, "ONLINE", "视频", "old")
        history = self.client.get(f"/api/conversations/{cid}/messages", headers=self.a).json()
        self.assertEqual([row["content"] for row in history], ["讲座", "在线视频", bili])
        self.assertNotIn("private/path", str(history))
        self.assertEqual(ChatService(cid).history(), [])

    def test_only_bilibili_links_accepted(self):
        cid = self.create(self.a)
        for url in (
            "https://www.youtube.com/watch?v=oBt53YbR9Kk",
            "https://youtu.be/oBt53YbR9Kk",
            "https://www.douyin.com/video/123",
            "https://example.org/video/BV1xG4y1F7nC",
            "https://www.bilibili.com.evil.org/video/BV1xG4y1F7nC",
            "https://www.bilibili.com:8443/video/BV1xG4y1F7nC",
            "https://www.bilibili.com/video/BV1xG4y1F7nC?p=0",
            "https://www.bilibili.com/bangumi/play/1",
        ):
            with self.subTest(url=url):
                response = self.client.post(
                    "/api/videos/url",
                    headers=self.a,
                    json={"conversation_id": cid, "url": url},
                )
                self.assertEqual(response.status_code, 400)
        created = self.client.post(
            "/api/videos/url",
            headers=self.a,
            json={"conversation_id": cid, "url": "https://m.bilibili.com/video/BV1xG4y1F7nC?p=2&spm=x"},
        )
        self.assertEqual(created.status_code, 201, created.text)
        with connection() as db:
            source = db.execute(
                "SELECT source FROM videos WHERE id=%s", (created.json()["video_id"],)
            ).fetchone()[0]
        self.assertEqual(source, "https://www.bilibili.com/video/BV1xG4y1F7nC?p=2")

    def test_legacy_online_video_is_read_only(self):
        cid = UUID(self.create(self.a))
        legacy = "https://www.youtube.com/watch?v=oBt53YbR9Kk"
        video_id, task_id, _ = TaskRepository().register(cid, legacy, "ONLINE", "视频", "old")
        self.assertEqual(
            self.client.post(f"/api/media/{cid}/{video_id}/play", headers=self.a).status_code, 400
        )
        with connection() as db:
            db.execute("UPDATE video_tasks SET status='PAUSED' WHERE id=%s", (task_id,))
        self.assertEqual(
            self.client.post(f"/api/videos/{video_id}/resume", headers=self.a).status_code, 400
        )
        # 历史来源的说明仍可按会话读取，不因来源不在支持范围而隐藏
        history = self.client.get(f"/api/conversations/{cid}/messages", headers=self.a).json()
        self.assertTrue(all(row.get("upload") in (None, "ONLINE") for row in history))

    def test_link_reuse_and_cancellation_are_bound_to_the_requested_task(self):
        first, second = self.create(self.a), self.create(self.a)

        def submit(cid):
            response = self.client.post(
                "/api/videos/url",
                headers=self.a,
                json={"conversation_id": cid, "url": "https://www.bilibili.com/video/BV1xG4y1F7nC"},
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
                files={"file": ("invalid.txt", b"not-video", "text/plain")},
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
            Usage(calls=1, measured=1, inputs=12, outputs=5, duration_ms=123),
            evidence=[{"video_id": str(uuid4()), "start_ms": 3000}],
        )
        with patch("backend.services.chat.ChatService") as service:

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
        self.assertEqual(body["usage"]["duration_ms"], 123)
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

    def test_waiting_history_identifies_the_original_task(self):
        from videomind.storage import pending

        key = self.create(self.a)
        cid = UUID(key)
        repo = TaskRepository()
        video, task, _ = repo.register(cid, "sample.mp4", "LOCAL", "原视频", "test")
        row = repo.videos_for_conversation(cid)[0]
        store = MemoryStore(cid)
        spec = {"tasks": {str(video): str(task)}, "vision": False, "mode": "full"}
        pending.enqueue(store, store.version(), "解析这段视频", row, spec)
        repo.register(cid, "other.mp4", "LOCAL", "其他视频", "test")
        url = f"/api/conversations/{key}/messages"
        result = self.client.get(url, headers=self.a)
        self.assertEqual(result.status_code, 200, result.text)
        (message,) = result.json()
        self.assertEqual(message["task_ids"], [str(task)])
        self.assertEqual(message["status"], "WAITING_FOR_VIDEO")
        self.assertNotIn("required_coverage", message)
        self.assertEqual(self.client.get(url, headers=self.b).status_code, 404)

    def test_chat_wait_receipt_and_sse_reconnect_cursor(self):
        conversation = self.create(self.a, "SSE")
        with patch("backend.services.chat.ChatService") as service:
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

    def test_user_limit_covers_json_and_stream_without_leaking_capacity(self):
        admission = self.client.app.state.admission

        path = f"/api/conversations/{self.create(self.a)}/messages"
        with patch.dict(os.environ, VIDEOMIND_USER_CHAT_CONCURRENCY="1"), admission.request(UUID(self.alice["id"]), "CHAT"):
            request = {"content":"test"}
            reply = self.client.post(path, headers=self.a, json=request)
            self.assertEqual(reply.status_code,429)
            self.assertEqual(reply.headers["Retry-After"],"1")
            streamed = self.client.post(path, headers={**self.a,"Accept":"text/event-stream"}, json=request)
            self.assertIn("agent.error",streamed.text)
            self.assertIn('"status":429',streamed.text)
            self.assertEqual(self.client.post(path,headers=self.b,json=request).status_code,404)

    def test_concurrent_question_is_rejected_without_duplication(self):
        from videomind.storage import cache

        key = self.create(self.a)
        with cache.lock("chat-" + key):
            r = self.client.post(
                f"/api/conversations/{key}/messages", headers=self.a, json={"content": "test"}
            )
        self.assertEqual(r.status_code, 409)
        self.assertFalse(MemoryStore(UUID(key)).turns())

    def test_visualization_stream_history_and_owner(self):
        import json
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage
        from videomind.storage.repositories import PartRepository, SegmentRepository

        from backend.services.chat import message_data

        key = self.create(self.a)
        cid = UUID(key)
        repo = TaskRepository()
        vid, task, _ = repo.register(cid, "window.mp4", "LOCAL", "滑动窗口", "fixture")
        part = PartRepository().create(task, vid, 0, 0, 9000, status="READY")
        SegmentRepository().create(vid, "SUBTITLE", 0, 9000, "全排列，used 数组，输入 [1,2,3]。", part_id=part)
        repo.update(task, status="READY", total_parts=1, completed_parts=1)
        spec = {"kind": "sliding_window", "title": "滑动窗口", "values": [2, 3, 1, 2, 4, 3], "target": 7}
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "get_video_content", "args": {}, "id": "a"}]),
            AIMessage(content="", tool_calls=[{"name": "extract_example", "id": "b", "args": {
                "algorithm":"permutations","variant":"used_array","nums":[1,2,3],"source_ids":["S0001"]}}]),
            AIMessage(content="", tool_calls=[{"name":"create_visualization","id":"c","args":{"candidate_id":"C1"}}]),
            AIMessage(content="全排列动画已生成"),
        ]
        model.invoke.return_value = AIMessage(content='{"supported":true}')
        route = f"/api/conversations/{key}/messages"
        with patch.object(ChatService, "_ensure_model", return_value=model):
            response = self.client.post(route, headers={**self.a, "Accept": "text/event-stream"},
                                        json={"content": "生成演示图，这样方便我理解算法的流程"})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertTrue(any(e.get("tool") == "create_visualization" for e in events))
        self.assertEqual(events[-1]["learning_artifacts"][0]["type"], "visualization")
        self.assertEqual(events[-1]["evidence"][0]["video_id"], str(vid))
        question, reply = self.client.get(route, headers=self.a).json()
        self.assertEqual(question["visualizations"], [])
        self.assertEqual(reply["learning_artifacts"], events[-1]["learning_artifacts"])
        self.assertEqual(self.client.get(route, headers=self.b).status_code, 404)
        event = message_data({**reply, "reply_error": None, "artifacts": [
            {"visualization": {"kind": "unknown"}}, {"visualization": spec},
        ]})
        self.assertEqual(event["visualizations"], [dict(spec, steps=[])])

    def test_http_trace_id_and_cors(self):
        identifier = uuid4().hex
        r = self.client.get("/api/auth/me",headers={
            "X-Trace-ID":identifier.upper(),"Origin":"http://127.0.0.1:5173"
        })
        self.assertEqual(r.status_code,401)
        self.assertEqual(r.headers["x-trace-id"],identifier)
        self.assertIn("X-Trace-ID",r.headers["access-control-expose-headers"])
        other = self.client.get("/health",headers={"X-Trace-ID":"0"*32})
        self.assertRegex(other.headers["x-trace-id"], "^[a-f0-9]{32}$")
        self.assertNotEqual(other.headers["x-trace-id"],"0"*32)
        self.assertNotEqual(other.headers["x-trace-id"],identifier)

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

    def test_client_turn_replay_and_focus(self):
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage

        cid = UUID(self.create(self.a))
        route = f"/api/conversations/{cid}/messages"
        repo = TaskRepository()
        first, _, _ = repo.register(cid, "first.mp4", "LOCAL", "甲", "fixture")
        second, _, _ = repo.register(cid, "second.mp4", "LOCAL", "乙", "fixture")
        payload = {"content": "你好", "request_id": str(uuid4()), "video_id": str(first)}
        model = Mock()
        model.invoke.side_effect = [AIMessage(content='{"mode":"chat"}'), AIMessage(content="您好")]
        with patch.object(ChatService, "_ensure_model", return_value=model):
            response = self.client.post(route, headers=self.a, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            replay = self.client.post(route, headers=self.a, json=payload)
            self.assertEqual(replay.json(), response.json())
            self.assertEqual(model.invoke.call_count, 2)
        self.assertEqual(len(MemoryStore(cid).turns()), 1)
        self.assertEqual(MemoryStore(cid).turns()[0].scope, [first])
        self.assertEqual(ChatService(cid).current_video_id, second)
        for change in ({"content": "另一题"}, {"video_id": str(second)}):
            self.assertEqual(self.client.post(route, headers=self.a, json=payload | change).status_code, 409)
        invalid = dict(payload, video_id=str(uuid4()), request_id=str(uuid4()))
        self.assertEqual(self.client.post(route, headers=self.a, json=invalid).status_code, 404)

    def test_attached_question_is_queued_once_and_replays_after_resume(self):
        from videomind.storage.repositories import PartRepository
        from videomind.workflow import resume

        cid = UUID(self.create(self.a))
        route = f"/api/conversations/{cid}/messages"
        repo = TaskRepository()
        video, task, _ = repo.register(cid, "waiting.mp4", "LOCAL", "待解析", "fixture")
        payload = {"content": "请总结", "request_id": str(uuid4()),
                   "video_id": str(video), "submitted_task_id": str(task)}
        with patch.object(ChatService, "_ensure_model", side_effect=AssertionError("unexpected model")):
            response = self.client.post(route, headers=self.a, json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            first = response.json()
            self.assertEqual(first["status"], "WAITING_FOR_VIDEO")
            self.assertNotIn("PENDING", first["answer"])
            again = self.client.post(route, headers=self.a, json=payload).json()
            self.assertEqual(first["turn_id"], again["turn_id"])
            self.assertEqual(len(self.client.get(route, headers=self.a).json()), 1)
            PartRepository().create(task, video, 0, 0, 1000, status="READY")
            repo.update(task, status="READY", completed_parts=1, total_parts=1)
            resume.scan(lambda req: ("完成总结", [], []))
            replay = self.client.post(route, headers=self.a, json=payload).json()
            self.assertEqual(replay["turn_id"], first["turn_id"])
            self.assertEqual(replay["answer"], "完成总结")
            self.assertEqual(len(self.client.get(route, headers=self.a).json()), 2)

    def test_live_steps_are_public_and_ordered_before_verified_answer(self):
        import json
        from unittest.mock import Mock

        from langchain_core.messages import AIMessage
        from videomind.workflow.pipeline import VideoWorkflow

        key = self.create(self.a)
        fixture = Path("agent/tests/fixtures/demo.srt").resolve()
        video, task, _ = TaskRepository().register(UUID(key), str(fixture), "LOCAL", "缓存", "test")
        VideoWorkflow(indexer=False).run(fixture, video_id=video, task_id=task)
        route = f"/api/conversations/{key}/messages"
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(
                content="不要公开的草稿",
                usage_metadata={"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
                tool_calls=[
                    {"id": "c1", "name": "get_video_content", "args": {"start_ms": 3000, "end_ms": 7000}}
                ],
            ),
            AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}'),
        ]
        model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
        with patch.object(ChatService, "_ensure_model", return_value=model):
            response = self.client.post(
                route, headers={**self.a, "Accept": "text/event-stream"}, json={"content": "空值缓存多久？"}
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/event-stream", response.headers["content-type"])
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(
            [e["stage"] for e in events[:-1]], ["context", "analyze", "tool", "tool_end", "respond", "verify"]
        )
        self.assertEqual(events[2]["tool"], "get_video_content")
        self.assertEqual(events[2]["call_id"], events[3]["call_id"])
        self.assertEqual(events[3]["status"], "done")
        self.assertGreaterEqual(events[3]["duration_ms"], 0)
        self.assertEqual(events[3]["count"], 1)
        self.assertNotIn("args", events[2])
        self.assertEqual(events[-1]["answer"], "空值缓存 60 秒。")
        self.assertNotIn("不要公开的草稿", response.text)
        history = self.client.get(route, headers=self.a).json()
        self.assertEqual(events[-1]["trace_id"],response.headers["X-Trace-ID"])
        self.assertEqual(history[-1]["trace_id"],response.headers["X-Trace-ID"])
        self.assertEqual(history[-1]["steps"], events[:-1])
        self.assertEqual(history[-1]["usage"], events[-1]["usage"])
        self.assertEqual(history[-1]["usage"]["total_tokens"], 17)
        self.assertIsNone(history[0]["usage"])
        self.assertEqual(history[-1]["tools"], [{"tool": "get_video_content", "action": None}])
        self.assertEqual(history[0]["tools"], [])
        self.assertEqual(
            self.client.post(
                route, headers={**self.b, "Accept": "text/event-stream"}, json={"content": "越权"}
            ).status_code,
            404,
        )

    def test_live_failed_request_does_not_leak_details(self):
        key = self.create(self.a)
        route = f"/api/conversations/{key}/messages"
        with patch.object(ChatService, "ask", side_effect=RuntimeError("sensitive")):
            response = self.client.post(
                route, headers={**self.a, "Accept": "text/event-stream"}, json={"content": "问题"}
            )
        self.assertIn("event: agent.error", response.text)
        self.assertNotIn("sensitive", response.text)
        self.assertNotIn("agent.result", response.text)

    def test_video_progress_includes_current_stage_and_task(self):
        key = self.create(self.a)
        repo = TaskRepository()
        video, task, _ = repo.register(UUID(key), "v-progress", "LOCAL", "缓存", "test")
        repo.update(task, status="PARTIAL", total_parts=8, completed_parts=3, current_stage="INDEXING")
        route = f"/api/conversations/{key}"
        row = self.client.get(route + "/videos", headers=self.a).json()[0]
        self.assertEqual(row["current_stage"], "INDEXING")
        self.assertEqual(row["task_id"], str(task))
        stream = self.client.get(route + "/events?timeout=1", headers=self.a)
        self.assertIn("event: video.progress", stream.text)
        self.assertIn('"progress":0.375', stream.text)
        self.assertIn(str(video), stream.text)
