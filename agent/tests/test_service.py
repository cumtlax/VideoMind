"""直接调用应用服务，验证与输入设备、消息展示无关的会话契约。"""

import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.service import ChatService
from videomind.storage import pending
from videomind.storage.database import initialize, use_database
from videomind.storage.repositories import TaskRepository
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

    def test_history_order_is_scoped_and_excludes_pending_input(self):
        chat = self.chat
        for i in range(9):
            chat.store.save(None, f"原问题 {i}", f"回答 {i}", [])
        other = ChatService.open("other", "demo", model_factory=self.factory)
        other.store.save(None, "其他人的原问题", "其他回答", [])
        self.model.invoke.side_effect = [
            AIMessage(content='{"mode":"chat","history_position":1,"history_role":"USER"}'),
            AIMessage(content='{"mode":"history","history_position":-2,"history_role":"ASSISTANT"}'),
        ]
        self.assertEqual(chat.ask("请复述我第一个问题").text, "原问题 0")
        self.assertEqual(chat.ask("你倒数第二次回答了什么").text, "回答 8")
        self.assertIsNone(chat.store.history_text(99, "USER"))
        self.assertEqual(other.store.history_text(1, "USER"), "其他人的原问题")
        self.invoke.assert_not_called()

    def test_boolean_trace_still_records_diagnostics(self):
        chat = ChatService(self.chat.conversation_id, trace=True, model_factory=self.factory)
        with self.assertLogs("videomind.runtime.telemetry") as logs:
            chat.ask("你好")
        self.assertIn("输入估算", " ".join(logs.output))

    def test_trace_callback_and_clear_conflict(self):
        events = []
        self.chat.trace = lambda *parts: events.append(parts)
        snapshot = self.chat.store.clear_snapshot()
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            self.chat.ask("你好")
        self.assertEqual(out.getvalue() + err.getvalue(), "")
        self.assertEqual(events[-1][0], "[本轮]")
        with self.assertRaises(ValueError):
            self.chat.store.clear(*snapshot)
        self.assertTrue(self.chat.history())
        self.chat.store.clear(*self.chat.store.clear_snapshot())
        self.assertEqual(self.chat.history(), [])

    def test_progress_only_returns_public_receipt(self):
        TaskRepository().register(self.chat.conversation_id, "one.mp4", "LOCAL", "示例", "demo")
        chat = ChatService(self.chat.conversation_id, model_factory=self.factory)
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"operation"}')]
        self.invoke.return_value = AIMessage(content="", tool_calls=[
            {"id": "a", "name": "load_video", "args": {"action": "status", "finish": True}}
        ])
        reply = chat.ask("当前视频解析进度如何")
        self.assertIsNone(reply.wait_status)
        self.assertIn("示例", reply.text)
        self.assertNotIn("|", reply.text)
        self.invoke.assert_called_once()

    def test_status_does_not_finish_analysis_or_leak_stage(self):
        TaskRepository().register(self.chat.conversation_id, "new.mp4", "LOCAL", "新视频", "demo")
        chat = ChatService(self.chat.conversation_id, model_factory=self.factory)
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"standard"}')]
        self.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"id":"s", "name":"load_video",
                                              "args":{"action":"status","finish":True}}]),
            AIMessage(content="", tool_calls=[{"id":"r", "name":"get_video_content","args":{}}]),
        ]
        reply = chat.ask("分析这段视频")
        self.assertEqual(self.invoke.call_count, 2)
        self.assertEqual(reply.wait_status, "WAITING_FOR_VIDEO")
        self.assertNotIn("PREPARING", reply.text)
        self.assertNotIn("PENDING", reply.text)

    def test_wait_receipt_reuses_turn_and_saves_one_answer(self):
        video, task, _ = TaskRepository().register(
            self.chat.conversation_id, str(uuid4()), "LOCAL", "待解析", "demo"
        )
        chat = ChatService(self.chat.conversation_id, model_factory=self.factory)
        self.assertEqual(chat.current_video_id, video)
        self.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"id": "w", "name": "get_video_content", "args": {}}])
        ] * 2
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"standard"}')] * 2
        first = chat.ask("视频讲了什么")
        duplicate = chat.ask("视频讲了什么")
        self.assertEqual(first.wait_status, "WAITING_FOR_VIDEO")
        self.assertEqual(first.turn_id, duplicate.turn_id)
        self.assertEqual(chat.history(), [])
        queued, = pending.waiting()
        self.assertEqual(queued.id, first.turn_id)
        TaskRepository().update(task, status="READY")
        resume.scan(lambda req: ("已完成", [], [], []))
        self.assertEqual(chat.history()[0].id, first.turn_id)
        self.assertEqual(chat.history()[0].answer, "已完成")
        self.assertFalse(pending.waiting())

    def test_model_failure_does_not_commit_a_turn(self):
        self.model.invoke.side_effect = [AIMessage(content='{"mode":"chat"}'), TimeoutError]
        with self.assertRaises(TimeoutError):
            self.chat.ask("你好")
        self.assertEqual(self.chat.history(), [])
        self.assertEqual(pending.waiting(), [])
