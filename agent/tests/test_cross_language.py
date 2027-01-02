import unittest
from unittest.mock import patch
from uuid import uuid4

from videomind.context.session import ToolContext
from videomind.rag.hybrid import search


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

    def test_agent_can_retry_in_source_language(self):
        ctx = ToolContext(uuid4())
        task = uuid4()
        with patch("videomind.context.session.SegmentRepository.evidence", return_value=self.rows), \
                patch("videomind.rag.hybrid._semantic", return_value=[]) as semantic:
            for query in ("洋流", "ocean currents"):
                _, result = ctx.lookup(ctx.conversation_id, task, 0, 3000, "SUBTITLE", query)
            self.assertEqual([c.args[1] for c in semantic.call_args_list], ["洋流", "ocean currents"])
            self.assertEqual(result.hits[0], self.rows[0])
            self.assertTrue(all(row in self.rows for row in result.hits))

    def test_semantic_hit_keeps_original_subtitle(self):
        with patch("videomind.rag.hybrid._semantic", return_value=[(self.rows[0][0], .85, 3)]):
            self.assertEqual(search(self.rows, "洋流", expand=False).hits, self.rows[:1])
