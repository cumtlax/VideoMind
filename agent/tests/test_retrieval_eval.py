import unittest
from math import log2
from unittest.mock import patch

from evaluation.retrieval import (
    blended,
    breakdown,
    evaluate,
    markdown,
    metrics,
    relevant_ids,
    summarize,
)


class RetrievalEvaluationTests(unittest.TestCase):
    def test_metrics_are_segment_based(self):
        score = metrics([9, 3, 3, 5, 4, 8, 7], {3, 4, 7})
        self.assertEqual(score["Hit@1"], 0)
        self.assertEqual(score["Hit@5"], 1)
        self.assertEqual(score["Recall@3"], 1 / 3)
        self.assertEqual(score["Recall@5"], 2 / 3)
        self.assertEqual(score["MRR@5"], 0.5)
        self.assertAlmostEqual(
            score["nDCG@5"], (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3) + 0.5)
        )

    def test_negatives_are_not_in_positive_denominator(self):
        examples = [
            {"metrics": {"x": metrics(r, gold)}}
            for r, gold in (
                ([1], {1}),
                ([], {1}),
                ([], set()),
                ([1], set()),
                ([], set()),
            )
        ]
        result = summarize(examples)["x"]
        self.assertEqual(result["Hit@1"], 0.5)
        self.assertAlmostEqual(result["empty"], 2 / 3, places=4)

    def test_report_handles_positive_only_and_negative_only_groups(self):
        def group(windows):
            return breakdown(
                [
                    {
                        "windows": windows,
                        "metrics": {"rerank": metrics([], {1} if windows else set())},
                    }
                ]
            )

        report = {
            "model": "test",
            "groups": {"a": group([[0, 1]]), "b": group([])},
            "sets": {},
        }
        md = markdown(report)
        self.assertIn("正例 1 · 负例 0", md)
        self.assertIn("正例 0 · 负例 1", md)
        self.assertIn("|—|1.0000|", md)

    def test_half_open_windows_and_bad_labels(self):
        rows = [(1, "ASR", 0, 1000, "x"), (2, "ASR", 1000, 2000, "y")]
        self.assertEqual(relevant_ids(rows, [[1, 2], [1.2, 1.5]]), {2})
        for win in [[0, 0], [2, 3], [-1, 2]]:
            with self.assertRaises(ValueError):
                relevant_ids(rows, [win])

    def test_blend_normalizes_each_channel(self):
        scores = {
            "lexical": {1: 12, 2: 4},
            "semantic": {3: 0.9, 2: 0.8},
            "lexical_weight": 1,
        }
        self.assertEqual(blended(scores)[0], 2)

    def test_raw_vectors_are_independent_and_missing_vectors_abort(self):
        rows = [(1, "ASR", 0, 1000, "foo"), (2, "ASR", 1000, 2000, "bar")]
        item = {"query": "unrelated", "windows": [[0, 1]]}
        with patch(
            "videomind.rag.hybrid._semantic", return_value=[(1, 0.3, 2), (2, 0.29, 2)]
        ) as search:
            result = evaluate(rows, item)
            self.assertEqual(result["ranks"]["pgvector"], [1, 2])
            self.assertFalse(result["ranks"]["filtered"])
            search.return_value = [(1, 0.7, 1)]
            with self.assertRaisesRegex(ValueError, "向量缺失"):
                evaluate(rows, item)
