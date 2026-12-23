from contextlib import chdir, closing, redirect_stdout
from io import StringIO
from pathlib import Path
from uuid import uuid4
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from videomind.core.agent import ask
from videomind.cli import main
from videomind.core.context import ContextBudget, fit, message_cost
from videomind.core.decision import video_task

from videomind.video.media import Cue
from videomind.memory import Memory
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_evidence import request
from tests.test_review import CUES, GOOD, ROOT, scripted


def learn(quote, field, value):
    return video_task(learning=[dict(quote=quote, field=field, value=value)])


def contents(messages):
    return "\n".join(m.content for m in messages)


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.session = uuid4().hex
        self.source = ROOT / "demo.srt"

    def memory(self, session="course", source=None):
        return self.enterContext(closing(Memory(source or self.source, CUES, self.session + session)))

    def test_archive_crosses_recent_window_and_recovers_original(self):
        with closing(Memory(self.source, CUES, self.session + "course")) as m:
            m.save("如何使用布隆过滤器", "先初始化。布隆过滤器可能误判。\n[S0007] 旧引用 https://example.invalid")
            for i in range(130):
                m.save(f"复习其他章节{i}", "讨论编码方式。")
        m = self.memory()
        text = contents(m.context("布隆过滤器呢？"))
        self.assertIn("布隆过滤器可能误判", text)
        limited = m.context("如何使用布隆过滤器", token_budget=92)
        self.assertIn("布隆过滤器可能误判", contents(limited))
        self.assertLessEqual(sum(map(message_cost, limited)), 92)
        self.assertNotIn("旧引用", text)
        self.assertNotIn("https://", text)
        recap = m.command("/recap 布隆过滤器")
        turn = m.archive.find("布隆过滤器")[0][0]
        self.assertIn(f"#{turn} ", recap)
        self.assertIn("旧引用", m.command(f"/turn {turn}"))
        self.assertNotIn("布隆过滤器", self.memory("other").command(f"/turn {turn}"))
        m.command("/clear")
        self.assertNotIn("布隆过滤器", m.command("/recap 布隆过滤器"))
        self.assertEqual(m.db.execute("SELECT count(*) FROM extract_terms WHERE media=%s AND session=%s", m.scope).fetchone()[0], 0)

    def test_old_database_backfill_is_idempotent(self):
        with closing(Memory(self.source, CUES, self.session + "course")) as m:
            for n in range(9):
                m.save(f"课程{n}", "学习要点")
            turn = m.archive.find(limit=99)[-1][0]
            with m.db:
                m.archive.clear()
        for _ in range(2):
            with closing(Memory(self.source, CUES, self.session + "course")) as m:
                self.assertEqual(len(m.archive.find(limit=99)), 7)
                self.assertIn("课程0", m.command(f"/turn {turn}"))
                self.assertIn("课程6", contents(m.context("接着复习", decision=video_task(recall="review"))))

    def test_conflict_resolution_forget_and_explicit_profile(self):
        m = self.memory()
        self.assertIsNotNone(m.record_declaration("以后请用 Java 举例。", learn("以后请用 Java 举例。", "示例语言", "Java")))
        m.record_declaration("我喜欢简洁的回答", learn("我喜欢简洁的回答", "讲解方式", "简洁"))
        m.save("以后换用 Python 举例，什么是缓存？", "缓存可以降低访问开销。", decision=learn("以后换用 Python 举例", "示例语言", "Python"))
        m.save("什么是过期策略", "以后请用 Rust 举例。")
        self.assertNotIn("Rust", m.command("/memory"))
        self.assertIn("Python", m.command("/memory"))
        self.assertIn("简洁", m.command("/memory"))
        self.assertNotIn("Java", contents(m.context("继续")))
        m.command("/profile 先讲原理")
        m.command("/remember 这一课先举例")
        other = self.memory(source=ROOT / "demo.mp4")
        self.assertIn("先讲原理", contents(other.context("继续")))
        self.assertNotIn("Python", contents(other.context("继续")))
        self.assertNotIn("这一课", other.command("/memory"))
        self.assertNotIn("先讲原理", self.memory("another").command("/profile"))
        m.command("/forget")
        self.assertNotIn("Python", contents(m.context("继续")))
        self.assertNotIn("简洁", m.command("/memory"))
        self.assertIn("Python", m.command("/history"))
        m.command("/clear")
        self.assertIn("先讲原理", m.command("/profile"))
        m.command("/unprofile")
        self.assertNotIn("先讲原理", other.command("/memory"))

    def test_learner_feedback_is_not_inferred_from_answers_or_temporary_requests(self):
        m = self.memory()
        for text in ["这次用 Java 举例", "老师说以后用 Java 举例", "我已经理解了双指针吗？", "我不理解为什么右移"]:
            self.assertFalse(video_task().signals(text).preferences or video_task().signals(text).progress)
        with self.assertRaises(ValueError):
            m.record_declaration("我没理解双指针", learn("我学会了", "已掌握", "双指针"))
        m.save("我没理解双指针", "我已经掌握了双指针", decision=learn("我没理解双指针", "待复习", "双指针"))
        self.assertIn("待复习 双指针", m.command("/state"))
        self.assertTrue(any(msg.content == "双指针" for msg in m.context("为什么呢？")))
        m.record_declaration("我已经掌握了双指针", learn("我已经掌握了双指针", "已掌握", "双指针"))
        self.assertNotIn("待复习", m.command("/state"))
        self.assertIn("已掌握 双指针", contents(m.context("继续学习")))
        self.assertNotIn("已掌握", self.memory("new").command("/state"))

    def test_active_demo_has_priority_over_large_profile(self):
        m = self.memory()
        m.command("/profile " + "详细讲解。" * 70)
        m.updates["demo"] = {"kind": "two", "title": "两数之和", "file": "demo.html",
                             "values": [1, 3, 8], "goal": 9}
        m.save("演示两数之和", "完成")
        text = contents(m.context("目标值改成 11", budget=380, token_budget=120))
        self.assertIn("[1, 3, 8]", text)
        self.assertNotIn("demo.html", text)
        self.assertNotIn("详细讲解", text)

    def test_archive_does_not_repeat_failures_or_file_paths(self):
        m = self.memory()
        m.save("证据问题", "当前证据不足，无法确认。")
        m.save("演示问题", "已生成交互演示\nD:/private/outputs/demos/hidden.html")
        m.save("新问题", "正文")
        m.save("下一问", "下一答")
        self.assertEqual(m.archive.find(), [])
        self.assertNotIn("hidden.html", contents(m.context("演示问题")))

    def test_two_budgets_and_atomic_history_pairs(self):
        m = self.memory()
        m.record_declaration("以后请用 Java 举例", learn("以后请用 Java 举例", "示例语言", "Java"))
        for i in range(15):
            m.save("学习递归" + str(i), "递归解法。" * 300)
        for budget in [0, 12, 100, 250, 600]:
            history = m.context("继续复习递归", budget=900, token_budget=budget)
            self.assertLessEqual(sum(map(message_cost, history)), budget)
            self.assertLessEqual(sum(len(h.content) for h in history), 900)
            self.assertEqual(sum(h.type == "ai" for h in history),
                             sum(h.id.startswith("vm-q-") for h in history))
            if budget >= 100:
                self.assertIn("学习递归14", contents(history))
        self.assertEqual(m.context("学习", token_budget=0), [])

    def test_cli_declaration_uses_model_once_and_recap_is_local(self):
        with patch.object(sys, "argv", ["main.py", str(self.source), "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=["以后用 Java 举例", "/memory", "/recap", "/exit"]), \
                patch("videomind.config.model_from_env", return_value=scripted(AIMessage(content="", tool_calls=[
                    {"id":"learn", "name":"update_learning", "args":{"learning":[
                        {"quote":"以后用 Java 举例","field":"示例语言","value":"Java"}]}}]))), redirect_stdout(StringIO()) as out:
            main()
        self.assertIn("示例语言 Java", out.getvalue())


class PackingTests(unittest.TestCase):
    def test_hidden_tool_rows_cannot_be_cited_by_guessing(self):
        cues = [Cue("S0001", 0, 5, "缓存的定义"), Cue("S0002", 5, 8, "缓存秘密" + "𠮷" * 500)]
        fake = {"answer":"缓存秘密", "sources":[{"id":"S0002", "quote":"缓存秘密"}]}
        raw = scripted(request("缓存"), fake, {"sources":[]})
        index = Retriever(cues, "keyword")
        with patch.object(index, "search", return_value=cues):
            answer = ask(MeteredModel(raw, Usage(), ContextBudget(2200)), cues, "缓存", index=index)
        self.assertNotIn("缓存秘密", answer)
        self.assertIn("不足", answer)
        tool = next(m for m in raw.invoke.call_args_list[1].args[0] if isinstance(m, ToolMessage))
        self.assertNotIn("S0002", tool.content)
        self.assertIn("S0001", tool.content)

    def test_deduplicate_only_identical_cues_without_breaking_protocol(self):
        shared = "[S0001 00:00:00.000–00:00:03.000] " + "重复内容" * 100
        older = AIMessage(content="", tool_calls=[{"id":"a", "name":"search_video", "args":{}}])
        newer = AIMessage(content="", tool_calls=[{"id":"b", "name":"get_transcript", "args":{}}])
        messages = [SystemMessage(content="规则"), HumanMessage(content="本轮问题"),
                    older, ToolMessage(content=shared+"\n[S0002 其他] 不能丢掉", tool_call_id="a"),
                    newer, ToolMessage(content=shared, tool_call_id="b")]
        limit = sum(map(message_cost, messages)) - 15
        packed, _, used = fit(messages, limit)
        self.assertLessEqual(used, limit)
        self.assertEqual(contents(packed).count(shared), 1)
        self.assertIn("不能丢掉", contents(packed))
        self.assertEqual([m.tool_call_id for m in packed if isinstance(m, ToolMessage)], ["a", "b"])
        self.assertEqual(contents(messages).count(shared), 2)

    def test_real_frame_survives_langchain_message_copy(self):
        frame = AIMessage(content="", tool_calls=[{"id":"f","name":"get_frames","args":{"timestamps":[14]}}])
        client = MeteredModel(scripted(frame, {"answer":"锁 30 秒","sources":[{"id":"F1"}]}), Usage())
        result = ask(client, CUES, "画面中锁过期时间是多少？", ROOT/"demo.mp4",
                     index=Retriever(CUES,"keyword"), include_evidence=True)
        self.assertIn("[F1]", result)

    def test_modal_word_does_not_break_time_binding(self):
        result = ask(scripted(request("空值缓存"), GOOD), CUES, "空值缓存应该设置多久？",
                     index=Retriever(CUES, "keyword"))
        self.assertIn("60 秒", result)
