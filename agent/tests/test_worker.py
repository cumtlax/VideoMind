"""真实 PostgreSQL，隔离 schema，手动推进重试时间，不向日常队列发布。"""

import os
import random
import string
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from videomind.service import ChatService
from videomind.storage import cache
from videomind.storage.database import (
    DatabaseError,
    connection,
    initialize,
)
from videomind.storage.models import SegmentDraft
from videomind.storage.repositories import SegmentRepository
from videomind.workflow.queue import TaskMessage
from videomind.workflow.worker import VideoWorker


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="worker_" + uuid4().hex,
            )
        )
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(cache, "ROOT", folder / "cache"))
        initialize()
        self.session = ChatService.open("worker-test", uuid4().hex).conversation_id
        self.queue = Mock()
        self.worker = VideoWorker(queue=self.queue)
        self.tasks = self.worker.tasks
        self.path = folder / "test.srt"
        self.path.write_text("bad", encoding="utf-8")
        self.video, self.task, _ = self.tasks.register(self.session, str(self.path), "LOCAL", "test", "v1")

    def send(self, generation=1):
        return self.worker.process(TaskMessage(self.task, generation).body())

    def test_reinitialize_preserves_long_text_and_unique_indexes(self):
        repo = SegmentRepository()
        with connection() as db:
            db.execute("CREATE INDEX video_vectors_segment_model ON video_vectors(segment_id, model)")
            db.execute(
                """INSERT INTO video_segments(id,video_id,task_id,segment_type,source_start_ms,source_end_ms,content)
                       VALUES(%s,%s,%s,'ASR',0,1000,'旧记录')""",
                (uuid4(), self.video, self.task),
            )
        initialize()
        with connection() as db:
            self.assertIsNone(db.execute("SELECT to_regclass('video_vectors_segment_model')").fetchone()[0])
            tables = db.execute("SELECT count(*) FROM pg_tables WHERE schemaname=current_schema()")
            self.assertEqual(tables.fetchone()[0], 10)
            unique = db.execute("""SELECT count(*) FROM pg_index
                WHERE indrelid='video_vectors'::regclass AND indisunique AND NOT indisprimary""")
            self.assertEqual(unique.fetchone()[0], 1)
        text = "长字幕" + "".join(random.Random(0).choices(string.ascii_letters, k=12000))
        for kind in ("ASR", "OCR", "SUBTITLE", "FRAME_DESCRIPTION"):

            def put(value, kind=kind):
                return repo.write_batch(self.video, self.task, [SegmentDraft(kind, 0, 1000, value)])[0]

            first = put(text)
            self.assertEqual(first, put(text))
            self.assertNotEqual(first, put(text + "尾"))
        with connection() as db:
            contents = [r[0] for r in db.execute("SELECT content FROM video_segments WHERE task_id=%s", (self.task,))]
        self.assertEqual(len(contents), 9)
        self.assertIn("旧记录", contents)
        self.assertEqual(contents.count(text), 4)

    def test_fair_dispatch_and_concurrent_publish(self):
        from concurrent.futures import ThreadPoolExecutor

        from videomind.storage.accounts import Workspace, register

        self.tasks.update(self.task, status="CANCELLED")
        self.enterContext(patch.dict(os.environ, VIDEOMIND_USER_ACTIVE_TASKS="1"))
        a, b = [Workspace(register(uuid4().hex, "test")["id"]) for _ in range(2)]

        def task(owner):
            cid = owner.create("测试")["id"]
            return self.tasks.register(cid, str(uuid4()), "LOCAL", "测试", "v1")[1]

        first, second, other = task(a), task(a), task(b)
        self.assertEqual(self.tasks.pending_delivery(), [(first,1),(other,1)])
        self.assertFalse(self.worker.publisher.submit(second))
        with ThreadPoolExecutor(5) as pool:
            self.assertEqual(sum(pool.map(self.worker.publisher.submit, [first]*5)),1)
        self.queue.publish.assert_called_once()
        self.assertEqual(self.tasks.pending_delivery(), [(other,1)])
        self.assertTrue(self.worker.publisher.submit(other))
        self.assertTrue(self.tasks.claim(first, 1))
        self.assertFalse(self.worker.publisher.submit(second))
        self.tasks.update(first, status="READY")
        self.assertTrue(self.worker.publisher.submit(second))

    def test_republish_inherits_stored_trace_id(self):
        from videomind.runtime.observability import trace, trace_id

        self.tasks.update(self.task,status="CANCELLED")
        with trace() as origin:
            _, task, _=self.tasks.register(self.session,str(uuid4()),"LOCAL","test","trace")
        observed=[]
        self.queue.publish.side_effect=lambda _: observed.append(trace_id()) or True
        with trace() as other:
            self.assertEqual(self.worker.publisher.republish_pending(),1)
            self.assertEqual(trace_id(),other)
        self.assertEqual(observed,[origin])
        self.assertEqual(self.tasks.details(task).trace_id.hex,origin)

    def test_publish_failure_and_expired_reservation(self):
        from videomind.storage import dispatch

        self.queue.publish.side_effect = OSError
        with self.assertRaises(OSError):
            self.worker.publisher.submit(self.task)
        self.assertEqual(self.tasks.details(self.task).delivery_state,"PENDING")
        self.assertTrue(dispatch.reserve(self.task,1))
        self.assertFalse(dispatch.reserve(self.task,1))
        with connection() as db:
            db.execute("UPDATE video_tasks SET updated_at=now()-interval '61 seconds' WHERE id=%s",(self.task,))
        self.queue.publish.side_effect = None
        self.assertEqual(self.worker.publisher.republish_pending(),1)
        self.assertEqual(self.tasks.details(self.task).delivery_state,"CONFIRMED")

    def test_transient_exhaustion_and_stale_delivery(self):
        def transient(*args, **kwargs):
            with connection() as db:
                db.execute("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='40001'; END $$")

        self.worker.workflow.run = Mock(side_effect=transient)
        for gen, seconds in enumerate([30, 120, 600], 1):
            self.assertTrue(self.send(gen))
            self.assertTrue(self.send(gen))
            self.assertTrue(self.send(gen + 1))
            self.assertEqual(self.worker.workflow.run.call_count, gen)
            self.assertEqual(self.worker.publisher.republish_pending(), 0)
            with connection() as db:
                row = db.execute(
                    """SELECT status,generation,delivery_state,
                    extract(epoch from next_retry_at-updated_at) FROM video_tasks WHERE id=%s""",
                    (self.task,),
                ).fetchone()
                self.assertEqual(row, ("RETRYING", gen + 1, "PENDING", seconds))
                db.execute("UPDATE video_tasks SET next_retry_at=now() WHERE id=%s", (self.task,))
            self.assertEqual(self.worker.publisher.republish_pending(), 1)
            self.queue.publish.assert_called_with(TaskMessage(self.task, gen + 1))
        self.assertFalse(self.send(4))
        self.assertEqual(self.tasks.details(self.task).status, "FAILED")
        self.assertEqual(self.worker.workflow.run.call_count, 4)
        self.assertFalse(self.tasks.pending_delivery())

    def test_permanent_sql_error_and_following_task(self):
        def permanent(*args, **kwargs):
            with connection() as db:
                db.execute("DO $$ BEGIN RAISE EXCEPTION USING ERRCODE='54000'; END $$")

        with patch.object(self.worker.workflow, "run", side_effect=permanent):
            self.assertFalse(self.send())
        self.assertEqual(self.tasks.details(self.task).status, "FAILED")
        self.assertIn("54000", self.tasks.videos_for_conversation(self.session)[0].error_message)
        self.path.write_text("1\n00:00:00,000 --> 00:00:10,000\n正常字幕\n", encoding="utf-8")
        _, self.task, _ = self.tasks.register(self.session, str(self.path), "LOCAL", "test", "new")
        self.assertTrue(self.send())
        self.assertTrue(self.send())
        self.assertEqual(self.tasks.details(self.task).status, "READY")

    def test_invalid_subtitle_no_retry(self):
        self.assertFalse(self.send())
        self.assertEqual(self.tasks.details(self.task).status, "FAILED")
        self.assertFalse(self.tasks.pending_delivery())

    def test_legacy_online_source_fails_without_network(self):
        video, task, _ = self.tasks.register(
            self.session, "https://www.youtube.com/watch?v=oBt53YbR9Kk", "ONLINE", "旧来源", "legacy"
        )
        with patch.object(self.worker.workflow, "run") as run:
            self.assertFalse(self.worker.process(TaskMessage(task, 1).body()))
        run.assert_not_called()
        self.assertEqual(self.tasks.details(task).status, "FAILED")
        self.assertNotIn(task, [t for t, _ in self.tasks.pending_delivery()])
        legacy = next(r for r in self.tasks.videos_for_conversation(self.session) if r.id == video)
        self.assertIn("仅保留历史记录", legacy.error_message)

    def test_uncommitted_failure_propagates_for_redelivery(self):
        with (
            patch.object(self.tasks, "record_failure", side_effect=DatabaseError(Mock(sqlstate="08006"))),
            self.assertRaises(DatabaseError),
        ):
            self.send()
        self.assertFalse(self.send())

    def test_cancellation_wins(self):
        def cancel(*args, **kwargs):
            self.tasks.update(self.task, status="CANCELLED")
            raise TimeoutError

        self.worker.workflow.run = cancel
        self.assertTrue(self.send())
        self.assertEqual(self.tasks.details(self.task).status, "CANCELLED")

    def test_same_task_concurrent_delivery_runs_once(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        gate = Barrier(2)

        def receive():
            gate.wait(timeout=5)
            return self.send()

        def work(*args, **kwargs):
            self.tasks.update(self.task, status="READY")

        with (
            patch.object(self.worker.workflow, "run", side_effect=work) as run,
            ThreadPoolExecutor(2) as pool,
        ):
            futures = [pool.submit(receive) for _ in range(2)]
            self.assertTrue(all(f.result(timeout=10) for f in futures))
            run.assert_called_once()

    def test_abandoned_processing_is_recovered(self):
        self.path.write_text("1\n00:00:00,000 --> 00:00:03,000\n恢复\n", encoding="utf-8")
        self.assertTrue(self.tasks.claim(self.task, 1))
        self.assertTrue(self.send())
        self.assertEqual(self.tasks.details(self.task).status, "READY")
