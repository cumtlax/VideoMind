"""阅卷规则、盲卷对齐、视觉凭据、裁判缓存和失败边界。"""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from evaluation.compare import compare
from evaluation.grade import load_run
from evaluation.judge import judge_call, material, validate
from evaluation.report import stats
from evaluation.runner import json_text
from evaluation.scoring import grade_case, overlap, retrieval_ranks, score_turn


def decision(**overrides):
    return {
        "correctness": 2,
        "coverage": 2,
        "grounding": 2,
        "refusal": False,
        "unsupported": False,
        "reason": "有据",
        "reference_issue": "",
        "context_ok": None,
        **overrides,
    }


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = {"video_id": "v", "type": "ASR", "segment_id": "s", "start_ms": 1000, "end_ms": 2000}
        self.target = {**self.source, "video_id": "01", "text": "示例"}
        self.tool = {
            "name": "search_video",
            "status": "ok",
            "args": {},
            "refs": {"S0001": {**self.source, "text": "示例"}},
        }
        self.turn = {
            "answer": "示例",
            "status": "returned",
            "outcome": "cited",
            "question": "问题",
            "evidence": [self.source],
            "tools": [self.tool],
            "retrievals": [],
            "elapsed_ms": 5,
            "usage": {"total_tokens": 10},
        }
        self.case = {
            "id": "demo",
            "number": 1,
            "video_map": {"v": "01"},
            "video_ids": ["01"],
            "turns": [self.turn],
            "status": "returned",
        }
        self.gold = {
            "answerable": True,
            "question": "问题",
            "reference_answer": "示例",
            "required_points": ["示例"],
            "evidence": [self.target],
            "scope_only": [],
        }
        self.ref = {
            "id": "demo",
            "video_ids": ["01"],
            "category": "fact",
            "accepted_tools": ["search_video"],
            "turns": [self.gold],
        }

    def score(self, **fields):
        return score_turn(self.case, self.ref, self.turn, self.gold, decision(**fields))

    def test_positive_and_partial(self):
        self.assertEqual(self.score()["score"], 100)
        self.assertEqual(self.score(coverage=1)["score"], 90)
        self.assertFalse(self.score(unsupported=True)["passed"])
        self.turn["evidence"] = []
        self.assertEqual(self.score()["parts"]["grounding"], 0)
        self.assertFalse(self.score()["passed"])

    def test_failure_is_not_a_valid_refusal(self):
        self.gold.update(answerable=False, evidence=[], scope_only=[self.target])
        self.ref["category"] = "unanswerable"
        self.turn.update(answer="未说明", outcome="abstained", evidence=[])
        self.assertTrue(self.score(refusal=True)["passed"])
        self.turn["outcome"] = "unverified"
        self.assertEqual(self.score(refusal=True)["score"], 0)
        self.assertFalse(self.score(refusal=True)["refusal"])
        self.turn["outcome"] = "cited"
        self.assertTrue(self.score(refusal=False)["passed"])
        self.assertFalse(self.score(refusal=True, unsupported=True)["passed"])

    def test_no_credit_for_wrong_video_or_timestamp(self):
        self.ref["category"] = "range"
        self.turn["evidence"] = [{**self.source, "start_ms": 2000, "end_ms": 3000}]
        self.assertFalse(self.score()["citations_ok"])
        self.case["video_map"]["v"] = "02"
        self.assertFalse(self.score()["tool_ok"])
        self.assertFalse(overlap({**self.target, "video_id": "02"}, self.target))

    def test_frame_tolerance_and_modality(self):
        frame = {**self.target, "type": "FRAME", "end_ms": 1000}
        self.assertFalse(overlap(self.target, frame))
        self.assertTrue(overlap({**frame, "type": "OCR", "start_ms": 2000}, frame))
        self.assertFalse(overlap({**frame, "start_ms": 2001}, frame))

    def test_first_query_only_and_dedup(self):
        query = {
            "query": "q",
            "video_id": "v",
            "ranks": {"BM25": ["a", "b"]},
            "candidate_windows": {"a": [0, 1000], "b": [1500, 1800]},
        }
        self.turn["retrievals"] = [dict(query, query=""), query, dict(query, ranks={"BM25": ["b"]})]
        ranks = retrieval_ranks(self.turn, self.case["video_map"], [self.target])
        self.assertEqual(len(ranks), 1)
        self.assertEqual(ranks[0]["ranks"]["BM25"], 2)
        self.assertIsNone(ranks[0]["ranks"]["重排序"])
        metrics = stats([grade_case(self.case, self.ref, [decision()])])
        self.assertEqual(metrics["retrieval"]["BM25"]["mrr5"], 0.5)
        self.assertIsNone(metrics["correct_refusal"]["pct"])

    def test_context_turns_do_not_double_weight_cases(self):
        self.case["turns"].append(dict(self.turn, outcome="unverified"))
        self.ref["turns"].append(self.gold)
        self.ref["category"] = "memory"
        scored = grade_case(self.case, self.ref, [decision(), decision(context_ok=True)])
        self.assertEqual(scored["score"], 50)
        self.assertFalse(scored["passed"])
        self.assertEqual(stats([scored])["context"]["hits"], 0)

    def test_reject_bad_judge_output(self):
        for rows in (
            [],
            [decision(correctness=3)],
            [decision(grounding=True)],
            [decision(context_ok=True)],
            [decision(reason="")],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate({"turns": rows}, 1)

    def test_invalid_evidence_never_sent_to_model(self):
        self.tool["refs"] = {}
        with self.assertRaises(KeyError):
            material(self.root, self.case, self.ref)
        self.gold["evidence"] = [dict(self.target, type="FRAME", file="../image.jpg", sha256="test")]
        with self.assertRaisesRegex(ValueError, "帧路径"):
            material(self.root, self.case, self.ref)

    def test_offline_cache_and_retry(self):
        client = Mock()

        def response(content):
            item = Mock(finish_reason="stop")
            item.message.content = content
            return Mock(choices=[item], usage=Mock(prompt_tokens=4, completion_tokens=2))

        client.chat.completions.create.side_effect = [
            response("not json"),
            response(json.dumps({"turns": [decision()]})),
        ]
        args = ("test", {"turns": [1]}, [], "judge", self.root)
        scored = judge_call(*args, client, validate)
        self.assertEqual(scored[1]["calls"], 2)
        self.assertEqual(judge_call(*args, None, validate), scored)
        with self.assertRaisesRegex(ValueError, "缺少"):
            judge_call("different", *args[1:], None, validate)

    def test_compare_rejects_ambiguous_grade_or_mismatched_paper(self):
        for run in ("old", "new"):
            folder = self.root / run
            grade = folder / "grading-one"
            grade.mkdir(parents=True)
            (folder / "run.json").write_text(json.dumps({"paper": run, "dataset": "same", "numbers": [1]}))
            (folder / "summary.json").write_text("{}")
            (grade / "metrics.json").write_text(json.dumps({"dataset": "same", "cases": 1}))
        old, new = self.root / "old", self.root / "new"
        with self.assertRaisesRegex(ValueError, "指纹"):
            compare(old, new)
        (old / "grading-two").mkdir()
        (old / "grading-two" / "metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "指定"):
            compare(old, new)
        with self.assertRaisesRegex(ValueError, "指纹"):
            compare(old / "grading-one", new)

    def test_reject_misaligned_answers(self):
        folder = self.root / "runs" / "demo"
        source = self.root / "candidates" / "version"
        for p in (folder, source):
            p.mkdir(parents=True)
        row = {"id": "demo", "questions": ["问题"], "video_ids": ["01"]}
        videos = {"01": {}}
        (source / "paper.jsonl").write_text(json.dumps(row))
        (source / "manifest.json").write_text(json.dumps({"videos": videos, "cases": 1}))
        (source / "review.jsonl").write_text(json.dumps(self.ref))
        (folder / "answers.jsonl").write_text(json.dumps(self.case))
        fingerprint = sha256(json_text([[{"number": 1, **row}], videos]).encode()).hexdigest()
        (folder / "run.json").write_text(
            json.dumps({"dataset": "version", "numbers": [1], "paper": fingerprint})
        )
        self.assertEqual(len(load_run(folder)[2]), 1)
        self.turn["question"] = "篡改"
        (folder / "answers.jsonl").write_text(json.dumps(self.case))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            load_run(folder)
