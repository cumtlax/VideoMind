"""直接调用应用服务，验证与输入设备、消息展示无关的会话契约。"""

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.service import ChatService
from videomind.storage.database import initialize, use_database
from videomind.storage.repositories import PartRepository, TaskRepository
from videomind.workflow import resume


class ChatServiceTests(unittest.TestCase):
    def test_invalid_title_rejected_before_accessing_storage(self):
        with patch("videomind.service.UserRepository") as users:
            for title in (" ", "x" * 65):
                with self.assertRaises(ValueError):
                    ChatService.open("test", title)
            users.assert_not_called()


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class ServiceDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(use_database(os.environ["VIDEOMIND_TEST_DSN"]))
        self.enterContext(patch.dict(os.environ, VIDEOMIND_SCHEMA="service_" + uuid4().hex))
        initialize()
        self.factory = Mock()
        self.model = self.factory.return_value
        self.invoke = self.model.bind_tools.return_value.invoke
        self.invoke.return_value = AIMessage(content='{"chat":"你好！"}')
        self.model.invoke.side_effect = [
            AIMessage(content='{"mode":"chat"}'), AIMessage(content="你好！"),
            AIMessage(content='{"mode":"chat"}'), AIMessage(content="在的。"),
        ]
        self.chat = ChatService.open("alice", "demo", model_factory=self.factory)

    def test_session_identity_and_lazy_model(self):
        self.factory.assert_not_called()
        first = self.chat.ask("你好")
        second = self.chat.ask("在吗")
        self.factory.assert_called_once_with()
        self.assertIsNone(first.wait_status)
        self.assertEqual(first.text, "你好！")
        self.assertNotEqual(first.turn_id, second.turn_id)
        self.assertIsNot(first.usage, second.usage)
        self.assertEqual(first.usage.calls, 2)
        reopened = ChatService.open("alice", "demo")
        self.assertEqual(reopened.conversation_id, self.chat.conversation_id)
        self.assertEqual([row.id for row in reopened.history()], [first.turn_id, second.turn_id])
        self.assertEqual(ChatService.open("bob", "demo").history(), [])
        self.assertEqual(ChatService.open("alice", "other").history(), [])

    def test_boolean_trace_still_records_diagnostics(self):
        chat = ChatService(self.chat.conversation_id, trace=True, model_factory=self.factory)
        with self.assertLogs("videomind.core.telemetry") as logs:
            chat.ask("你好")
        self.assertIn("输入估算", " ".join(logs.output))

    def test_trace_callback_and_clear_conflict(self):
        events = []
        self.chat.trace = lambda *parts: events.append(parts)
        snapshot = self.chat.clear_snapshot()
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            self.chat.ask("你好")
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.assertEqual(events[-1][0], "[本轮]")
        with self.assertRaises(ValueError):
            self.chat.clear(snapshot)
        self.assertTrue(self.chat.history())
        self.chat.clear(self.chat.clear_snapshot())
        self.assertEqual(self.chat.history(), [])

    def test_wait_receipt_reuses_turn_and_notification(self):
        video, task, _ = TaskRepository().register(
            self.chat.conversation_id, str(uuid4()), "LOCAL", "待解析", "demo"
        )
        chat = ChatService(self.chat.conversation_id, model_factory=self.factory)
        self.assertEqual(chat.current_video_id, video)
        self.invoke.return_value = AIMessage(content='{"wait_for":{"mode":"full"}}')
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"standard"}')] * 2
        first = chat.ask("视频讲了什么")
        duplicate = chat.ask("视频讲了什么")
        self.assertEqual(first.wait_status, "WAITING_FOR_VIDEO")
        self.assertEqual(first.turn_id, duplicate.turn_id)
        self.assertEqual(chat.history(), [])
        self.assertEqual(chat.notices(include_waiting=True)[0][0], first.turn_id)
        self.assertEqual(len(chat.progress()[1]), 1)
        PartRepository().create(task, video, 0, 0, 1000, status="READY")
        TaskRepository().update(task, status="READY", total_parts=1, completed_parts=1)
        resume.scan(lambda req: ("已完成", [], []))
        self.assertEqual(chat.history()[0].id, first.turn_id)
        self.assertEqual(chat.notices()[0][0], first.turn_id)
        chat.acknowledge(first.turn_id)
        self.assertFalse(chat.notices())

    def test_model_failure_does_not_commit_a_turn(self):
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"chat"}'), TimeoutError]
        with self.assertRaises(TimeoutError):
            self.chat.ask("你好")
        self.assertEqual(self.chat.history(), [])
        self.assertEqual(self.chat.notices(include_waiting=True), [])
