import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from videomind.core.agent import ask
from videomind.core.decision import video_task
from videomind.video.media import read_srt
from videomind.rag.retrieval import Retriever


ROOT = Path(__file__).resolve().parents[2] / "examples"
CUES = read_srt(ROOT / "demo.srt")
TTL = {"question": "空值缓存多久？", "query": "空值缓存", "visual": False}
FILTER = {"question": "编号变化怎么办？", "query": "布隆过滤器", "visual": False}
PASS = {"passed": True}
GOOD = {"answer": "60 秒", "sources": [{"id": "S0002", "quote": "空值缓存 60 秒"}]}


def scripted(*replies):
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.side_effect = [r if isinstance(r, AIMessage) else
                                AIMessage(content=json.dumps(r, ensure_ascii=False)) for r in replies]
    return model


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.index = Retriever(CUES, "keyword")
        self.index.search = Mock(wraps=self.index.search)

    def test_only_failed_task_retried(self):
        bad = {"answer": "不用过滤器", "sources": [{"id": "S0003", "quote": "布隆过滤器"}]}
        model = scripted({"tasks": [TTL, FILTER]}, GOOD, PASS, bad,
                         {"passed": False, "reason": "否定与原文冲突", "query": "商品编号"},
                         dict(bad, answer="考虑布隆过滤器"), PASS)
        answer = ask(model, CUES, "分别说明空值缓存时长和编号变化的处理", decision=video_task(deep=True), index=self.index, include_evidence=True)
        self.assertIn("00:00:03.000", answer)
        self.assertIn("考虑布隆过滤器", answer)
        self.assertNotIn("不用过滤器", answer)
        self.assertEqual([c.args[0] for c in self.index.search.call_args_list],
                         ["空值缓存", "布隆过滤器", "商品编号"])
        self.assertIn("否定与原文冲突", model.invoke.call_args_list[-2].args[0][-2].content)

    def test_one_failed_task_keeps_verified_answer(self):
        empty = {"answer": "未知", "sources": []}
        model = scripted({"tasks": [TTL, FILTER]}, GOOD, PASS, empty, empty)
        result = ask(model, CUES, "分别说明两项", decision=video_task(deep=True), index=self.index)
        self.assertIn("60 秒", result)
        self.assertIn("无法确认", result)
        self.assertEqual(model.invoke.call_count, 5)

    def test_wrong_units_rejected_before_review(self):
        model = scripted({"tasks": [TTL]}, dict(GOOD, answer="60 分钟"),
                         dict(GOOD, answer="1 分钟"), PASS)
        result = ask(model, CUES, "多久", index=self.index, strategy="deep")
        self.assertIn("1 分钟", result)
        self.assertNotIn("60 分钟", result)

    def test_unknown_source_and_bad_verdict_stop(self):
        model = scripted({"tasks": [TTL]}, dict(GOOD, sources=[{"id": "F8"}]),
                         GOOD, {"passed": "false"})
        result = ask(model, CUES, "时长", index=self.index, strategy="deep")
        self.assertIn("无法确认", result)
        self.assertNotIn("60 秒", result)
        self.assertEqual(self.index.search.call_count, 2)

    def test_no_evidence_and_invalid_plan(self):
        empty = {"sources": [], "answer": "猜测"}
        model = scripted(AIMessage(content="bad"), empty, empty)
        result = ask(model, CUES, "火星温度", index=self.index, strategy="deep")
        self.assertIn("无法确认", result)
        self.assertNotIn("猜测", result)
        self.assertEqual(model.invoke.call_count, 3)

    def test_visual_requires_frame_and_reviewer_sees_it(self):
        task = {"question": "画面中的锁时长？", "query": "锁", "visual": True}
        model = scripted({"tasks": [task]})
        self.assertIn("--vision", ask(model, CUES, "看图", index=self.index, strategy="deep"))
        request = AIMessage(content="", tool_calls=[{"id": "a", "name": "get_frames",
                                                    "args": {"timestamps": [14]}}])
        model = scripted({"tasks": [task]}, request,
                         {"answer": "30 秒", "sources": [{"id": "F1"}]}, PASS)
        result = ask(model, CUES, "看图", ROOT / "demo.mp4", index=self.index, strategy="deep", include_evidence=True)
        self.assertIn("00:00:14.000", result)
        parts = model.invoke.call_args.args[0][-1].content
        self.assertEqual(parts[-1]["type"], "image_url")
