from contextlib import chdir, closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from videomind.core.agent import ask
from videomind.core.context import ContextBudget, fit, message_cost
from videomind.generation.demo import plan_demo
from videomind.memory import Memory
from videomind.generation.overview import batches
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_agent_tools import calls
from tests.test_demo import payload
from tests.test_review import CUES, ROOT, GOOD, scripted


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.index = Retriever(CUES, "keyword")

    def session(self, name="study"):
        return closing(Memory(ROOT / "demo.srt", CUES, Path.cwd().name + name))

    def demo(self, mem, request, reuse=False):
        call = calls(("create_demo", request))
        call.tool_calls[0]["args"]["reuse_previous"] = reuse
        result = ask(scripted(call, {"results": ["R1"]}), CUES, request,
                     history=mem.context(request), index=self.index, memory=mem)
        mem.save(request, result)
        return payload(Path(result.splitlines()[-1]))

    def test_restart_and_change_only_one_parameter(self):
        with self.session() as mem:
            self.demo(mem, "两数之和 [1,3,5,8,11] 目标9")
            for n in range(8):
                mem.save(f"无关问题{n}", "无关回答")
        with self.session("other") as other:
            self.assertEqual(other.study(), {})
        with self.session() as mem:
            self.assertIn("目标值 9", mem.command("/state"))
            self.assertEqual(mem.context("继续", 0), [])
            spec = self.demo(mem, "只把目标改成 12", True)
            self.assertEqual((spec["values"], spec["goal"]), ([1, 3, 5, 8, 11], 12))
            spec = self.demo(mem, "换成 [2,4,8,9]", True)
            self.assertEqual((spec["values"], spec["goal"]), ([2, 4, 8, 9], 12))
            self.assertNotIn(str(Path.cwd()), str(mem.context("刚才的演示")))
            spec = self.demo(mem, "三数之和", True)
            self.assertEqual(spec["goal"], 0)
            mem.command("/clear")
            self.assertEqual(mem.study(), {})
            self.assertEqual(mem.context("继续"), [])

    def test_only_delivered_state_committed(self):
        with self.session() as mem:
            self.demo(mem, "二分查找")
            model = scripted(calls(("create_demo", "三数之和"), ("summarize_video", "概括")),
                             GOOD, {"results": ["R2"]})
            result = ask(model, CUES, "概括", index=self.index, memory=mem)
            self.assertNotIn("summary", mem.study())
            mem.save("概括", result)
            self.assertEqual(mem.study()["demo"]["kind"], "binary")
            for i in range(5):
                mem.save(str(i), "无关")
            self.assertIn("60 秒", str(mem.context("接着说")))

    def test_semantic_recall_without_keyword_overlap(self):
        encoder = Mock(multilingual=False)
        encoder.encode.side_effect = lambda texts: np.array([
            [1., 0.] if "失效" in t or "过期" in t else [0., 1.] for t in texts])
        with self.session() as mem:
            for q in ["何时过期", "水星", "金星", "木星"]:
                mem.save(q, "已讨论")
            self.assertNotIn("何时过期", str(mem.context("多久失效")))
            text = str(mem.context("多久失效", encoder=encoder))
            self.assertIn("何时过期", text)
            self.assertNotIn("水星", text)
            mem.context("多久失效", encoder=encoder)
            self.assertEqual(len(encoder.encode.call_args.args[0]), 1)
            mem.command("/clear")
            self.assertFalse(mem.archive.find())


class ContextTests(unittest.TestCase):
    def test_old_exchange_removed_as_unit_with_images_and_result_id_preserved(self):
        old = AIMessage(content="", tool_calls=[
            {"name": "get_frames", "args": {"timestamps": [1]}, "id": "frame"},
            {"name": "summarize_video", "args": {"request": "概要"}, "id": "summary"}])
        image = HumanMessage(content=[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,xxx"}}])
        messages = [SystemMessage(content="规则"), HumanMessage(content="问题"), old,
                    ToolMessage(content="F1", tool_call_id="frame"),
                    ToolMessage(content="[R1]\n摘要", tool_call_id="summary"), image,
                    calls(("create_demo", "两数之和")), ToolMessage(content="[R2]\n文件", tool_call_id="call0")]
        packed, initial, total = fit(messages, 500, schema=80)
        self.assertGreater(initial, 1024)
        self.assertLessEqual(total, 500)
        self.assertIn("R1", str(packed))
        self.assertEqual(packed[:2], messages[:2])
        self.assertEqual(packed[-2:], messages[-2:])
        self.assertNotIn(image, packed)
        self.assertEqual([m.tool_call_id for m in packed if isinstance(m, ToolMessage)], ["call0"])
        self.assertIn(image, messages)

    def test_history_removed_in_pairs_and_newest_cues_stay_whole(self):
        messages = [SystemMessage(content="规则"), HumanMessage(content="旧问题", id="vm-q-0"),
                    AIMessage(content="旧回答" * 300, id="vm-a-0"), HumanMessage(content="现在的问题"),
                    calls(("search_video", "缓存")), ToolMessage(tool_call_id="call0",
                    content="[S1] 缓存 160 秒\n[S2] " + "无关示例" * 300)]
        fitted, _, cost = fit(messages, 300)
        self.assertNotIn("旧问题", str(fitted))
        self.assertNotIn("旧回答", str(fitted))
        self.assertIn("现在的问题", str(fitted))
        self.assertIn("160 秒", fitted[-1].content)
        self.assertNotIn("S2", fitted[-1].content)
        self.assertIn("S2", messages[-1].content)
        self.assertEqual(cost, 4 + sum(map(message_cost, fitted)))

    def test_oversized_question_stops_before_spending_budget(self):
        raw = scripted(GOOD)
        usage = Usage()
        client = MeteredModel(raw, usage, ContextBudget(1024))
        with self.assertRaisesRegex(ValueError, "必要输入"):
            client.invoke([HumanMessage(content="超长问题" * 2000)])
        raw.invoke.assert_not_called()
        self.assertEqual(usage.calls, 0)

    def test_long_caption_is_split_without_loss(self):
        from videomind.video.media import Cue
        text = "连续的长字幕，不能遗漏内容。" * 200
        packets = list(batches([Cue("S1", 0, 60, text)], token_limit=300))
        self.assertGreater(len(packets), 1)
        self.assertEqual("".join(c.text for p in packets for c in p), text)

    def test_usage_feedback_applies_to_bound_and_unbound_calls(self):
        reply = AIMessage(content="ok", usage_metadata={"input_tokens": 1800, "output_tokens": 1,
                                                        "total_tokens": 1801})
        raw = scripted(reply)
        client = MeteredModel(raw, Usage(), ContextBudget(4096))
        before = client.context.available
        client.bind_tools([]).invoke([HumanMessage(content="test " * 900)])
        self.assertLess(client.context.available, before)

    def test_overflow_after_creation_keeps_real_file(self):
        with TemporaryDirectory() as folder, chdir(folder):
            raw = scripted(calls(("create_demo", "二分查找" + "额外说明" * 2000)))
            result = ask(MeteredModel(raw, Usage(), ContextBudget(4096)), CUES,
                         "生成二分查找演示", index=Retriever(CUES, "keyword"))
            self.assertIn("--context-tokens", result)
            self.assertTrue(Path(result.splitlines()[-1]).is_file())
            raw.invoke.assert_called_once()

    def test_demo_sampling_keeps_search_hit_and_tail(self):
        from videomind.video.media import Cue
        cues = [Cue(f"S{i}", i, i+1, "两数之和双指针移动" * 20) for i in range(200)]
        index = Mock()
        index.search.return_value = [cues[1]]
        raw = scripted({"kind": "two", "ids": ["S1", "S199"]})
        model = MeteredModel(raw, Usage(), ContextBudget(4096))
        _, refs = plan_demo(model, cues, "这个算法", [], index)
        self.assertEqual(refs, [cues[1], cues[-1]])
        self.assertLess(sum(map(message_cost, raw.invoke.call_args.args[0])), model.context.available)
