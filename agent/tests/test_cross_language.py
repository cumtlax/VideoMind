import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.rag.hybrid import search
from videomind.rag.rewrite import rewriter
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.telemetry import capture


class CrossLanguageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("videomind.rag.hybrid.rank_documents", side_effect=ValueError))
        self.rows = [
            (uuid4(), "SUBTITLE", i * 1000, (i + 1) * 1000, text)
            for i, text in enumerate(
                [
                    "Ocean currents move heat.",
                    "A distant coast.",
                    "The forest is green.",
                ]
            )
        ]
        self.translate = Mock(return_value=("ocean currents", "ocean heat circulation"))

    def nearest(self, *values):
        return [(self.rows[i][0], score, 3) for i, score in enumerate(values)]

    def test_cross_language_support_recovers_weak_semantic(self):
        weak = self.nearest(0.429, 0.424, 0.423)
        with patch("videomind.rag.hybrid._semantic", return_value=weak):
            self.assertFalse(search(self.rows, "洋流").hits)
            scores = {}
            result = search(
                self.rows, "洋流", rewrite=self.translate, expand=False, scores=scores
            )
            self.assertFalse(scores["fixed"])
        self.assertEqual(result.hits[0], self.rows[0])
        self.assertFalse(result.ranks["原查询"])
        self.assertIn("中英双路", result.status)
        self.translate.assert_called_once()

    def test_unrelated_expansion_alone_cannot_lower_threshold(self):
        self.translate.return_value = ("baking time", "ocean currents heat")
        with patch(
            "videomind.rag.hybrid._semantic",
            return_value=self.nearest(0.432, 0.421, 0.412),
        ):
            self.assertFalse(search(self.rows, "烘烤时间", rewrite=self.translate).hits)

    def test_fallback_on_translation_vector_failure_and_no_out_of_scope_rows(self):
        strong = self.nearest(0.90, 0.79, 0.78)
        with patch(
            "videomind.rag.hybrid._semantic", side_effect=[strong, strong, ValueError()]
        ) as fn:
            original = search(self.rows, "洋流")
            result = search(
                self.rows + [(uuid4(), "SUMMARY", 0, 3000, "ocean")],
                "洋流",
                rewrite=self.translate,
            )
        self.assertEqual(original, result)
        self.assertEqual(fn.call_args.args[0], self.rows)

    def test_monolingual_and_unavailable_vectors_never_rewrite(self):
        with patch(
            "videomind.rag.hybrid._semantic", return_value=self.nearest(0.9, 0.8, 0.78)
        ) as fn:
            search(self.rows, "ocean", rewrite=self.translate)
            search(
                [(self.rows[0][0], "ASR", 0, 10, "这是海洋的洋流")],
                "洋流",
                rewrite=self.translate,
            )
            search(self.rows, "洋流", hybrid=False, rewrite=self.translate)
            fn.return_value = []
            search(self.rows, "洋流", rewrite=self.translate)
        self.translate.assert_not_called()

    def test_conflicting_rewrite_keeps_original_leader(self):
        rows = self.rows + [
            (uuid4(), "ASR", 3000, 4000, "Heat and oceans.") for _ in range(4)
        ]
        primary = [(rows[2][0], 0.93, 7)]
        translated = [(r[0], 0.9, 7) for i, r in enumerate(rows) if i != 2]
        with patch("videomind.rag.hybrid._semantic", side_effect=[primary, translated]):
            result = search(rows, "森林", rewrite=self.translate)
        self.assertIn(rows[2][0], result.ranks["重排序"])

    def test_tool_lookup_never_returns_translation_as_evidence(self):
        ctx = ToolContext(uuid4(), rewrite=self.translate)
        with (
            patch(
                "videomind.context.session.SegmentRepository.evidence",
                return_value=self.rows,
            ),
            patch(
                "videomind.rag.hybrid._semantic",
                return_value=self.nearest(0.432, 0.424, 0.412),
            ),
        ):
            _, result = ctx.lookup(
                ctx.conversation_id, uuid4(), 0, 3000, "SUBTITLE", "洋流"
            )
        self.assertEqual(result.hits[0], self.rows[0])
        self.assertTrue(all(row in self.rows for row in result.hits))

    def test_original_breaks_equal_core_overlap_tie(self):
        from videomind.rag.rerank import cross_rank
        from videomind.rag.retrieval import Retriever
        from videomind.video.media import Cue

        index = Retriever(
            [Cue("a", 0, 1, "ocean currents"), Cue("b", 1, 2, "warm ocean currents")]
        )
        with patch("videomind.rag.rerank.rerank", return_value=[1, 0]):
            _, _, ranked = cross_rank(
                index, ("ocean currents", "warm"), [("b", 0.90, 2), ("a", 0.89, 2)], [0]
            )
        self.assertEqual(ranked, [0, 1])

    def test_bounded_rewrite_memo_usage_and_failure(self):
        client = Mock()
        client.invoke.side_effect = [
            AIMessage(
                content='{"query":"ocean currents","terms":["current","circulation"]}'
            ),
            AIMessage(content="not json"),
            TimeoutError(),
            AIMessage(content='{"query":"洋流","terms":"wave"}'),
        ]
        model = MeteredModel(client, Usage(7))
        rewrite = rewriter(model)
        with capture() as events:
            for _ in range(2):
                self.assertEqual(
                    rewrite("洋流", ("ocean",)),
                    ("ocean currents", "current circulation"),
                )
            self.assertIsNone(rewrite("洋流", ("coast",)))
            self.assertIsNone(rewrite("海水", ()))
            self.assertIsNone(rewrite("海浪", ()))
            self.assertIsNone(rewrite("预算不足", ()))
        self.assertEqual(model.remaining, 3)
        self.assertEqual(client.invoke.call_count, 4)
        self.assertEqual(model.last_input, ())
        self.assertEqual([e["stage"] for e in events], ["query_rewrite"] * 4)
