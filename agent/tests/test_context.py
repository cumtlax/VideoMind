"""上下文预算与真实 PostgreSQL 会话隔离。"""

import os
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.context.tokens import message_cost
from videomind.service import ChatService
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
        self.chat = ChatService.open(uuid4().hex, "测试")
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
        self.assertEqual(ChatService(self.chat.conversation_id).current_video_id,self.a)
        # 另一轮开始时选中第二段，在生成期间用户已切到第一段。
        third=TaskRepository().register(self.chat.conversation_id,str(uuid4()),"LOCAL","三","abc")[0]
        TaskRepository().select_video(self.chat.conversation_id,self.a)
        self.db.save(self.b,"分析第三个","回答",[],scope=[third],follow_video=third)
        self.assertEqual(ChatService(self.chat.conversation_id).current_video_id,self.a)

    def test_verified_correction_exits_recall_but_remains_in_history(self):
        from videomind.storage.repositories import PartRepository, SegmentRepository

        video = next(r for r in self.chat.videos() if r.id == self.a)
        part = PartRepository().create(video.task_id,self.a,0,0,10000,status="READY")
        sid = SegmentRepository().create(self.a,"ASR",0,1000,"实际测得耗时60秒。",part_id=part)
        TaskRepository().update(video.task_id,status="READY",total_parts=1,completed_parts=1)
        old = self.db.save(self.a, "耗时多少？","耗时30秒", [
            {"video_id":str(self.a),"task_id":str(video.task_id),"segment_id":str(sid),"type":"ASR"}
        ])
        self.chat.model.invoke.side_effect = [
            AIMessage(content='{"mode":"feedback","basis":"video","recheck":true,"query":"耗时"}'),
            AIMessage(content='{"verdict":"supported"}'),
            AIMessage(content='{"relation":"conflict","index":1,"old":"耗时30秒","new":"耗时60秒","replace":true}'),
        ]
        self.chat.model.bind_tools.return_value.invoke.return_value = AIMessage(
            content='{"answer":"耗时60秒","sources":[{"id":"S0001"}]}')
        with patch("videomind.rag.hybrid._semantic", return_value=[]):
            result = self.chat.ask("前后矛盾，请重新核对耗时。")
        self.assertIn("更正",result.text)
        self.assertIn("60秒",result.text)
        self.assertNotIn(old, [t.id for t in self.db.turns([self.a])])
        self.assertTrue(next(t for t in self.db.turns() if t.id==old).invalidated)
        self.assertEqual(self.db.turns([self.b])[-1].answer,"隔离结论")

    def test_comparison_history_only_inherits_current_tasks_before_cutoff(self):
        from dataclasses import replace

        videos = self.chat.videos()
        refs = [{"video_id":str(v.id), "task_id":str(v.task_id), "item":i}
                for i, v in enumerate(videos,1)]
        notes = {str(v.id):{"task":str(v.task_id),"answer":"原结论"+v.title} for v in videos}
        previous = self.db.turns()[-1].time
        self.db.save(None, "比较耗电", "两片结果", refs, scope=[self.a,self.b],
                     artifacts=[{"comparison":notes}])
        h = History(self.db, self.chat.policy, self.chat.metered())
        hint = h.comparison_hint(self.b, videos)
        self.assertEqual(hint, {"targets":[1,2],"question":"比较耗电"})
        self.assertNotIn("原结论", str(hint))
        self.assertNotIn("两片结果", str(h.build([self.b], "耗电", 0)[0]))
        self.assertEqual(h.last_comparison[1], notes)
        self.assertEqual(h.comparison_section(videos[0]), "原结论"+videos[0].title)
        self.assertEqual(h.comparison_section(replace(videos[0],task_id=uuid4())), "")
        changed = [replace(videos[0],task_id=uuid4()),videos[1]]
        self.assertIsNone(h.comparison_hint(self.b, changed))
        self.assertIsNone(h.last_comparison)
        h.before = previous
        self.assertIsNone(h.comparison_hint(self.a, videos))

    def test_intervening_single_turn_stops_implicit_comparison(self):
        videos = self.chat.videos()
        refs = [{"video_id":str(v.id), "task_id":str(v.task_id), "item":i}
                for i, v in enumerate(videos,1)]
        self.db.save(None, "比较", "逐片内容", refs, scope=[self.a,self.b])
        self.assertTrue(self.db.recent_comparison(self.a))
        self.db.save(self.a, "当前视频", "单片内容", refs[:1], scope=[self.a])
        self.assertIsNone(self.db.recent_comparison(self.a))

    def test_recall_restart_and_scope(self):
        self.assertEqual(ChatService(self.chat.conversation_id).current_video_id, self.b)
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
        self.chat.trace = lambda *parts: print(*parts, file=sys.stderr)
        self.chat.model.invoke.return_value.usage_metadata = {
            "input_tokens": 400,
            "output_tokens": 11,
            "total_tokens": 411,
        }
        with redirect_stderr(StringIO()) as log:
            self.chat.compact()
            self.chat.compact()
        self.assertEqual(log.getvalue().count("[手动压缩]"), 2)
        self.assertEqual(log.getvalue().count("合计 411 tokens"), 1)
        self.assertIn("未调用主模型", log.getvalue())

    def test_manual_off_and_correction(self):
        self.assertIn("tokens", str(self.chat.compact()))
        self.assertIn("没有新的", str(self.chat.compact()))
        self.chat.model.invoke.assert_called_once()
        self.assertIn("历史摘要", str(self.history()))
        self.assertIn("卡布奇诺", str(self.chat.history()))
        self.chat.policy = Policy("off", 0.8, 32000, 30000, 990000)
        self.assertNotIn("历史摘要", str(self.history()))
        self.assertIsNone(self.chat.compact())
        self.db.save(self.a, "更正", "已更正", [], correction=self.first)
        self.assertIsNone(self.db.summary([self.a]))
        self.assertNotIn("卡布奇诺", str(self.history()))
        self.assertIn("已更正", str(self.chat.history()))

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
        self.assertNotIn("卡布奇诺", str(self.chat.history()))
        self.assertIn("卡布奇诺", str(self.chat.history(offset=10)))
        self.assertEqual(len(self.db.turns()), 12)
        self.chat.clear(self.chat.clear_snapshot())
        self.assertFalse(self.db.turns())

    def test_summary_failure_keeps_raw(self):
        self.chat.model.invoke.side_effect = RuntimeError()
        self.assertIn("失败", str(self.chat.compact()))
        self.assertEqual(len(self.db.turns()), 8)
        self.assertIsNone(self.db.summary([self.a]))

    def test_switch_replaces_history_in_loop(self):
        self.chat.model.invoke.return_value = AIMessage(content='{"mode":"operation"}')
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
        self.chat.ask("切回第二个视频")
        final = str(bound.invoke.call_args.args[0])
        self.assertIn("隔离内容", final)
        self.assertNotIn("卡布奇诺", final)
        self.assertEqual(self.chat.current_video_id, self.b)
