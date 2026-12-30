"""上下文预算与真实 PostgreSQL 会话隔离。"""

import os
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.cli.app import VideoMindCLI, write_trace
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.context.tokens import message_cost
from videomind.storage.database import initialize
from videomind.storage.repositories import TaskRepository


class BudgetTests(unittest.TestCase):
    def test_reserved_output(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(Policy.load().limit, 991808)
            os.environ["VIDEOMIND_MODEL_CONTEXT_TOKENS"] = "128000"
            self.assertEqual(Policy.load().limit, 119808)
            os.environ["VIDEOMIND_COMPRESSION_THRESHOLD"] = "0"
            with self.assertRaises(ValueError):
                Policy.load()


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class ContextTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="videomind_test_memory",
                VIDEOMIND_COMPRESSION_MODE="manual",
            )
        )
        initialize()
        self.cli = VideoMindCLI(uuid4().hex)
        self.chat = self.cli.chat
        self.db = self.chat.store
        self.a, self.b = [
            TaskRepository().register(self.chat.conversation_id, str(uuid4()), "LOCAL", name, "abc")[0]
            for name in ("一", "二")
        ]
        self.chat.current_video_id = self.a
        self.chat.model = Mock()
        self.chat.model.invoke.return_value = AIMessage(content="摘要：之前讨论了咖啡。")
        self.first = self.db.save(self.a, "卡布奇诺", "制作咖啡需要牛奶。" * 10, [])
        for i in range(5):
            self.db.save(self.a, "数字" + str(i), "选择排序说明" * 12, [])
        self.db.save(self.b, "隔离内容", "隔离结论", [])
        self.db.save(None, "比较", "比较结果", [], scope=[self.a, self.b])

    def history(self, scope=None, query="卡布奇诺"):
        model = self.chat.metered()
        return History(self.db, self.chat.policy, model).build(scope or [self.a], query)[0]

    def test_follow_evidence_respects_concurrent_selection(self):
        self.db.save(self.b,"分析第一个","回答",[],scope=[self.a],follow_video=self.a)
        self.assertEqual(VideoMindCLI(self.cli.session).chat.current_video_id,self.a)
        # 另一轮开始时选中第二段，在生成期间用户已切到第一段。
        third=TaskRepository().register(self.chat.conversation_id,str(uuid4()),"LOCAL","三","abc")[0]
        TaskRepository().select_video(self.chat.conversation_id,self.a)
        self.db.save(self.b,"分析第三个","回答",[],scope=[third],follow_video=third)
        self.assertEqual(VideoMindCLI(self.cli.session).chat.current_video_id,self.a)

    def test_recall_restart_and_scope(self):
        self.assertEqual(VideoMindCLI(self.cli.session).chat.current_video_id, self.b)
        text = str(self.history())
        self.assertIn("卡布奇诺", text)
        self.assertNotIn("隔离内容", text)
        self.assertNotIn("比较结果", text)
        self.assertIn("比较结果", str(self.history([self.b, self.a])))
        self.assertNotIn("卡布奇诺", str(self.history([self.b])))
        self.assertTrue(self.db.turns([self.a], self.model_name())[0].indexed)

    def model_name(self):
        from videomind.rag.embedding import model_id

        return model_id()

    def test_manual_compaction_usage(self):
        self.chat.trace = write_trace
        self.chat.model.invoke.return_value.usage_metadata = {
            "input_tokens": 400,
            "output_tokens": 11,
            "total_tokens": 411,
        }
        with redirect_stderr(StringIO()) as log:
            self.cli.command("/compact")
            self.cli.command("/compact")
        self.assertEqual(log.getvalue().count("[手动压缩]"), 2)
        self.assertEqual(log.getvalue().count("合计 411 tokens"), 1)
        self.assertIn("未调用主模型", log.getvalue())

    def test_manual_off_and_correction(self):
        self.assertIn("tokens", self.cli.command("/compact"))
        self.assertIn("没有新的", self.cli.command("/compact"))
        self.chat.model.invoke.assert_called_once()
        self.assertIn("历史摘要", str(self.history()))
        self.assertIn("卡布奇诺", self.cli.command("/history"))
        self.chat.policy = Policy("off", 0.8, 32000, 30000, 990000)
        self.assertNotIn("历史摘要", str(self.history()))
        self.assertIn("关闭", self.cli.command("/compact"))
        self.db.save(self.a, "更正", "已更正", [], correction=self.first)
        self.assertIsNone(self.db.summary([self.a]))
        self.assertNotIn("卡布奇诺", str(self.history()))
        self.assertIn("已更正", self.cli.command("/history"))

    def test_auto_and_limits(self):
        self.chat.policy = Policy("auto", 0.5, 400, 500, 991808)
        messages = self.history()
        self.assertLessEqual(sum(message_cost(m) for m in messages), 400)
        self.assertLessEqual(sum(len(m.content) for m in messages), 500)
        self.assertIn("数字4", str(messages))
        self.assertTrue(self.db.summary([self.a]))
        self.chat.policy = Policy("auto", 0.5, 0, 500, 991808)
        self.assertEqual(self.history(), [])

    def test_summary_excludes_covered_turn_even_after_auto_compaction(self):
        self.chat.policy = Policy("auto", 0.01, 32000, 30000, 991808)
        self.chat.model.invoke.return_value = AIMessage(content="卡布奇诺使用牛奶和咖啡。")
        h = History(self.db, self.chat.policy, self.chat.metered())
        msgs, _ = h.build([self.a], "卡布奇诺")
        self.assertIn("vm-summary", [m.id for m in msgs])
        self.assertNotIn(str(self.first), h.visible)
        self.assertNotIn(str(self.first), str(msgs))
        self.assertEqual(len(self.db.turns([self.a])), 6)

    def test_missing_fact_and_correction_can_use_original(self):
        self.db.summarize([self.a], [self.first], "卡布奇诺的做法。", self.db.version())
        for query in ("牛奶", "请更正卡布奇诺的原话"):
            h = History(self.db, self.chat.policy, self.chat.metered())
            msgs, _ = h.build([self.a], query)
            self.assertNotIn("vm-summary", [m.id for m in msgs])
            self.assertIn(str(self.first), h.visible)
            self.assertIn("牛奶", str(msgs))

    def test_oversized_summary_does_not_hide_original(self):
        self.db.summarize([self.a], [self.first], "卡布奇诺" * 2000, self.db.version())
        self.chat.policy = Policy("manual", 0.8, 32000, 2000, 991808)
        msgs = self.history()
        self.assertNotIn("vm-summary", [m.id for m in msgs])
        self.assertIn(str(self.first), str(msgs))

    def test_uncovered_recall_with_summary_and_keyword_fallback(self):
        self.db.summarize([self.a], [self.first], "卡布奇诺的配方", self.db.version())
        with patch("videomind.context.builder.encode", side_effect=ValueError("offline")):
            msgs = self.history(query="卡布奇诺和数字0")
        self.assertIn("vm-summary", [m.id for m in msgs])
        self.assertIn("数字0", str(msgs))
        self.assertNotIn(str(self.first), str(msgs))

    def test_weak_matches_and_unrelated_summary(self):
        self.db.summarize([self.a], [self.first], "卡布奇诺的配方", self.db.version())
        with patch.object(self.db, "nearest", return_value=[(self.first, 0.42)]):
            msgs = self.history(query="视频里哪个数据库支持事务？")
        self.assertFalse(any(m.id.startswith(("vm-recap-", "vm-summary")) for m in msgs))

    def test_semantic_only_high_confidence_and_repeat_filter(self):
        duplicate = self.db.save(self.a, "卡布奇诺", "制作咖啡需要牛奶。" * 10, [])
        for i in range(4):
            self.db.save(self.a, f"最近一轮{i}", "近期讨论", [])
        with patch.object(self.db, "nearest", return_value=[(self.first, 0.95), (duplicate, 0.94)]):
            msgs = self.history(query="cappuccino recipe")
        self.assertEqual(sum(m.id.startswith("vm-recap-") for m in msgs), 1)

    def test_no_late_writes(self):
        version = self.db.version()
        self.db.clear(version)
        with self.assertRaises(ValueError):
            self.db.summarize([self.a], [self.first], "失效摘要", version)
        with self.assertRaises(ValueError):
            self.db.save(self.a, "旧", "旧", [], version=version)
        self.assertEqual(self.db.turns(), [])
        self.assertEqual(len(self.chat.context().videos()), 2)

    def test_history_pages_and_clear(self):
        for i in range(4):
            self.db.save(self.b, "更多", "补充", [])
        self.assertNotIn("卡布奇诺", self.cli.command("/history"))
        self.assertIn("卡布奇诺", self.cli.command("/history 2"))
        with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True):
            with patch("builtins.input", return_value=""):
                self.cli.command("/clear")
            self.assertEqual(len(self.db.turns()), 12)
            with patch("builtins.input", return_value="确认清空"):
                self.cli.command("/clear")
        self.assertFalse(self.db.turns())

    def test_summary_failure_keeps_raw(self):
        self.chat.model.invoke.side_effect = RuntimeError()
        self.assertIn("失败", self.cli.command("/compact"))
        self.assertEqual(len(self.db.turns()), 8)
        self.assertIsNone(self.db.summary([self.a]))

    def test_switch_replaces_history_in_loop(self):
        bound = self.chat.model.bind_tools.return_value
        bound.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "a", "name": "load_video", "args": {"action": "switch", "video_id": "2"}}
                ],
            ),
            AIMessage(content='{"chat":"已切换"}'),
        ]
        self.cli.ask("切回第二个视频")
        final = str(bound.invoke.call_args.args[0])
        self.assertIn("隔离内容", final)
        self.assertNotIn("卡布奇诺", final)
        self.assertEqual(self.chat.current_video_id, self.b)
