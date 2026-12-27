"""只用小型夹具与模拟模型验证出题和审核卷隔离。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from evaluation.export import cases_from, exam, export
from evaluation.generate import generate, validate_plan
from evaluation.questions import Job, jobs
from evaluation.sources import Video


def turn(question="空值缓存多久？", ids=("01S0001",)):
    return {"question": question, "answer": "60 秒", "points": ["60 秒"], "ids": list(ids)}


def video(root, key, n=4):
    refs = {
        f"{key}S{i + 1:04}": {
            "video_id": key,
            "start_ms": i * 1000,
            "end_ms": (i + 1) * 1000,
            "type": "ASR",
            "text": "空值缓存 60 秒。",
        }
        for i in range(n)
    }
    return Video(key, root / (key + ".mp4"), n * 1000, refs, "ASR")


class ExamTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.v = video(self.root, "01")
        self.job = Job("01-text-1", {"fact1": "fact"}, self.v.evidence)

    def test_plan_counts_and_bounds(self):
        plan = json.loads(Path("evaluation/plan.json").read_text("utf8"))
        validate_plan(plan)
        videos = {k: video(self.root, k) for k in plan}
        with self.assertRaisesRegex(ValueError, "时间越界"):
            list(jobs(videos, plan, Mock()))
        for v in videos.values():
            v.duration_ms = 14000000
        tasks = list(jobs(videos, plan, lambda *_: b"jpeg"))
        self.assertEqual(sum(2 if k == "pair" else 1 for j in tasks for k in j.slots.values()), 100)
        self.assertEqual(sum(bool(j.image) for j in tasks), 10)
        plan["01"]["compare"] = "01"
        with self.assertRaises(ValueError):
            validate_plan(plan)

    def test_provenance_and_scope(self):
        for raw in ({"fact1": [turn(ids=["02S0001"])]}, {"fact1": []}, {"other": [turn()]}):
            with self.assertRaises(ValueError):
                self.job.validate(json.dumps(raw))
        self.job.slots = {"q": "compare"}
        self.job.refs.update(video(self.root, "02").evidence)
        with self.assertRaisesRegex(ValueError, "另一段"):
            self.job.validate(json.dumps({"q": [turn()]}))
        result = self.job.validate(json.dumps({"q": [turn(ids=["01S0001", "02S0001"])]}))
        self.assertEqual(cases_from([self.job], [result])[0]["video_ids"], ["01", "02"])

    def test_summary_needs_evidence_across_timeline(self):
        refs = video(self.root, "01", 150).evidence
        for r in refs.values():
            r["text"] = "内容" * 450
        job = Job("all", {"q": "summary"}, refs)
        self.assertEqual(len(job.visible()), 100)
        missing = next(k for k in refs if k not in job.visible())
        for ids in ([missing, "01S0150"], ["01S0001"]):
            with self.assertRaises(ValueError):
                job.validate(json.dumps({"q": [dict(turn(ids=ids), points=["开头", "中间", "结尾"])]}))

    def test_pair_memory_and_blind_paper(self):
        self.job.slots = {"p": "pair", "m": "memory"}
        data = self.job.validate(
            json.dumps(
                {
                    "p": [turn(), turn("缓存空结果会保留多长时间？")],
                    "m": [turn("这里在处理哪个问题？"), turn("它的有效期呢？")],
                }
            )
        )
        a, b, c = cases_from([self.job], [data])
        self.assertEqual(a["group_id"], b["group_id"])
        self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(len(exam(c)["questions"]), 2)
        self.assertEqual(set(exam(a)), {"id", "video_ids", "questions"})
        self.assertNotIn("60", exam(a)["questions"][0])
        self.assertEqual(a["turns"][0]["evidence"][0]["text"], "空值缓存 60 秒。")
        self.assertEqual(a["review_status"], "pending")

    def test_refusal_scope_and_no_answer_leak(self):
        self.job.slots = {"q": "unanswerable"}
        c = cases_from([self.job], [{"q": [turn("视频中提到了多少用户？")]}])[0]
        t = c["turns"][0]
        self.assertFalse(t["answerable"])
        self.assertEqual(t["evidence"], [])
        self.assertTrue(t["scope_only"])
        self.assertIn("00:00:01.000", t["question"])
        self.assertNotIn("60", t["reference_answer"])

    def test_retry_cache_invalidation_and_offline(self):
        with patch("evaluation.generate.ask", side_effect=["bad", json.dumps({"fact1": [turn()]})]) as model:
            data = generate(self.job, self.root, object(), "qwen")
            self.assertEqual(model.call_count, 2)
            self.assertEqual(generate(self.job, self.root, None, "qwen"), data)
            self.job.refs["01S0001"]["text"] = "changed"
            with self.assertRaisesRegex(ValueError, "缓存"):
                generate(self.job, self.root, None, "qwen")
        with patch("evaluation.generate.ask", return_value="bad") as model, self.assertRaises(ValueError):
            generate(self.job, self.root, object(), "qwen")
        self.assertEqual(model.call_count, 3)

    def test_export_immutable_and_edit_revalidated(self):
        raw = [{"fact1": [turn()]}]
        args = (self.root, {"01": self.v}, "test", [self.job], raw)
        target = export(*args)
        self.assertEqual(export(*args), target)
        self.assertEqual(
            set(json.loads((target / "paper.jsonl").read_text(encoding="utf8"))),
            {"id", "video_ids", "questions"},
        )
        with self.assertRaises(ValueError):
            export(*args, edits={self.job.name: {"fact1": [turn(ids=["bad"])]}})
        self.assertNotEqual(
            target, export(*args, edits={self.job.name: {"fact1": [turn("问题改写后有效期是多久？")]}})
        )
