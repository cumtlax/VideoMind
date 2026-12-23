from contextlib import chdir, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from videomind.core.agent import ask
from videomind.evaluate import evaluate
from videomind.memory import Memory
from videomind.video.prepare import previews
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage, job_key
from tests.test_review import CUES, FILTER, GOOD, PASS, ROOT, TTL, scripted


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.index = Retriever(CUES, "keyword")

    def test_resume_after_limit_without_repeating_verified_task(self):
        q = "分别介绍两项"
        job = job_key(q, [], "deep", False, False)
        model = scripted({"tasks": [TTL, FILTER]}, GOOD, PASS)
        usage = Usage(limit=3)
        with closing(Memory(ROOT / "demo.srt", CUES, "test")) as mem:
            with self.assertRaisesRegex(ValueError, "模型请求上限"):
                ask(MeteredModel(model, usage), CUES, q, index=self.index, strategy="deep",
                    memory=mem, job=job)
            self.assertEqual(len(mem.checkpoint(job)["answers"]), 1)
            self.assertEqual(usage.calls, 3)
            self.assertIsNone(mem.checkpoint(job_key(q, [], "deep", True, False)))
        second = scripted({"answer": "考虑布隆过滤器",
                           "sources": [{"id": "S0003", "quote": "布隆过滤器"}]}, PASS)
        with closing(Memory(ROOT / "demo.srt", CUES, "test")) as mem:
            result = ask(second, CUES, q, index=self.index, strategy="deep", memory=mem, job=job)
            self.assertIn("60 秒", result)
            self.assertIn("考虑布隆过滤器", result)
            self.assertEqual(second.invoke.call_count, 2)
            mem.save(q, result, job)
            self.assertIsNone(mem.checkpoint(job))
            self.assertEqual(len(mem.rows(10)), 1)
            mem.store(job, {"partial": True})
            mem.command("/clear")
            self.assertIsNone(mem.checkpoint(job))

    def test_accounting_across_bound_models(self):
        usage = Usage()
        reply = AIMessage(content="ok", usage_metadata={
            "input_tokens": 100, "output_tokens": 20, "total_tokens": 120})
        model = MeteredModel(scripted(reply, reply, AIMessage(content="ok")), usage)
        model.invoke([])
        model.bind_tools([]).invoke([])
        self.assertIn("0.000280", usage.summary([1, 2]))
        model.invoke([])
        self.assertNotIn("费用", usage.summary([1, 2]))

    def test_partial_previews_resume(self):
        barrier = Barrier(2, timeout=5)
        video = ROOT / "demo.mp4"

        def interrupted(_, t):
            barrier.wait()
            if t == 12:
                raise ValueError("interrupted")
            return b"\xff\xd8mock\xff\xd9"

        with patch("videomind.video.prepare.extract", side_effect=interrupted), self.assertRaises(ValueError):
            previews(video, [0, 12], workers=2)
        with patch("videomind.video.prepare.extract", return_value=b"\xff\xd8new\xff\xd9") as extract:
            self.assertEqual(previews(video, [0, 12]), 1)
            extract.assert_called_once_with(video, 12)

    def test_metrics(self):
        report = evaluate(self.index, [{"query": "空值缓存", "windows": [[3, 7], [12, 16]]},
                                       {"query": "火星", "windows": []}], 2)
        self.assertEqual(report["recall@5"], 0.5)
        self.assertEqual(report["mrr@5"], 1)
        self.assertEqual(report["empty_negative_rate"], 1)
        self.assertEqual(report["queries_timed"], 4)
