"""阶段 7。使用真实 PostgreSQL 和可控模型，模拟分段完成、进程退出和重投。"""

import os
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind import resume
from videomind.storage import pending
from videomind.storage.v24_database import initialize
from videomind.storage.v24_repositories import (
    PartRepository,
    SegmentRepository,
    TaskRepository,
)
from videomind.v24_cli import V24CLI
from videomind.workflow.coverage import covered


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": "call", "name": name, "args": args}])


class CoverageTests(unittest.TestCase):
    def test_gap_and_adjacent(self):
        self.assertFalse(covered([[0, 2000], [3000, 6000]], 1000, 5000))
        self.assertTrue(covered([[2000, 5000], [0, 2000]], 1000, 5000))


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class PendingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="pending_" + uuid4().hex,
            )
        )
        initialize()
        self.cli = V24CLI(uuid4().hex)
        self.session = self.cli.conversation_id
        self.repo = TaskRepository()
        self.video, self.task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "缓存", "demo")
        self.cli.current_video_id = self.video
        self.cli.model = Mock()
        self.invoke = self.cli.model.bind_tools.return_value.invoke
        self.start = call("get_video_content", start_ms=0, end_ms=10000)
        self.end = call("get_video_content", start_ms=90000, end_ms=100000)
        self.reply = AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}')
        self.part(0)

    def part(self, n):
        part = PartRepository().create(self.task, self.video, n, n * 90000, (n + 1) * 90000, status="READY")
        SegmentRepository().create(
            self.video, "SUBTITLE", n * 90000, n * 90000 + 9000, "空值缓存 60 秒。", part_id=part
        )
        self.repo.update(self.task, status="PARTIAL", total_parts=3, completed_parts=n + 1)

    def queue(self):
        self.invoke.side_effect = [self.end]
        return self.cli.ask("90 到 100 秒讲了什么")

    def test_partial_and_resume_in_original_session(self):
        self.invoke.side_effect = [self.start, self.reply]
        answer = self.cli.ask("前十秒讲了什么")
        self.assertIn("60 秒", answer)
        self.assertIn("仅依据", answer)
        self.assertIn("问题已保存", self.queue())
        self.assertIn("无需重复", self.queue())
        self.assertEqual(len(pending.waiting()), 1)
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [self.end, self.reply]

        def respond(req):
            return resume.answer(req, lambda: model)

        resume.scan(respond)
        model.bind_tools.assert_not_called()
        other, _, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "其他", "new")
        self.part(1)
        resume.scan(respond)
        resume.scan(respond)
        model.bind_tools.assert_called_once()
        restarted = V24CLI(self.cli.session)
        self.assertEqual(restarted.current_video_id, other)
        turns = restarted.store.turns([self.video])
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[-1].evidence[0]["start_ms"], 90000)
        self.assertEqual(len(pending.notices(self.session)), 1)
        with patch("builtins.print") as output:
            restarted.notifications()
            restarted.notifications()
            output.assert_called_once()

    def test_full_wait_restart_and_clear(self):
        self.invoke.side_effect = [call("create_output", type="summary")]
        self.assertIn("自动回答", self.cli.ask("概括整段视频"))
        responder = Mock()
        resume.scan(responder)
        responder.assert_not_called()
        req = pending.waiting()[0]
        self.assertTrue(pending.claim(req))
        self.assertFalse(pending.claim(req))
        pending.recover()
        self.assertTrue(pending.claim(req))
        self.cli.store.clear(self.cli.store.version())
        self.assertFalse(pending.finish(req, "迟到的结果"))
        self.assertFalse(self.cli.store.turns())

    def test_failure_and_retry(self):
        self.queue()
        self.repo.update(self.task, status="FAILED")
        model = Mock()
        resume.scan(model)
        model.assert_not_called()
        self.assertEqual(pending.notices(self.session)[0][3], "FAILED")
        self.repo.update(self.task, status="PARTIAL")
        self.assertIn("问题已保存", self.queue())
        self.part(1)
        resume.scan(Mock(side_effect=ValueError()))
        self.assertEqual(len(pending.notices(self.session)), 2)

    def test_superseded_task(self):
        self.queue()
        self.repo.create(self.video, conversation_id=self.session, config_fingerprint="updated")
        responder = Mock()
        resume.scan(responder)
        responder.assert_not_called()
        self.assertIn("来源已变更", pending.notices(self.session)[0][4])
