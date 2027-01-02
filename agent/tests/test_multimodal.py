"""独立的时间窗口、OCR 及引用校验回归，无需云端密钥。"""

import unittest
from unittest.mock import patch
from uuid import uuid4

from videomind.rag.retrieval import with_neighbors
from videomind.rag.hybrid import search


def segment(kind, start, text):
    return (uuid4(), kind, start, start + (900 if kind in {"ASR", "SUBTITLE"} else 1), text)


class RetrievalTests(unittest.TestCase):
    def test_legacy_ocr_text_stays_available_as_source(self):
        raw = "<table><tr><td>矩阵输入</td><td>[[1, -2], [3, 4]]</td></tr></table>"
        rows = [segment("ASR", 0, "查看矩阵输入"), segment("OCR", 270840, raw)]
        result = search(rows, "矩阵输入", hybrid=False, expand=False)
        self.assertIn(rows[1], result.hits)

    def test_code_frame_does_not_displace_earlier_example(self):
        rows = [segment("OCR", 8000, "示例输入 root=[2,1,3]"),
                segment("OCR", 160000, "示例输入 def dfs(root):")]
        rows += [segment("FRAME_DESCRIPTION", i*1000, f"示例输入画面{i}") for i in range(5)]
        def prefer_code(query, docs):
            return sorted(range(len(docs)), key=lambda i: ("def" not in docs[i], "root=[" in docs[i]))
        with patch("videomind.rag.hybrid._semantic", return_value=[]), patch(
            "videomind.rag.hybrid.rank_documents", side_effect=prefer_code
        ):
            result = search(rows, "示例输入", expand=False)
        self.assertIn(rows[0], result.hits)
        self.assertIn(rows[1], result.hits)

    def test_rerank_cannot_drop_both_screen_channels(self):
        rows = [segment("ASR", i*1000, f"显卡功耗实测第{i}次") for i in range(10)]
        rows.extend([segment("OCR", 100000, "显卡功耗 30W"),
                     segment("FRAME_DESCRIPTION", 100000, "显卡功耗测试曲线"),
                     segment("OCR", 200000, "别的话题")])
        with patch("videomind.rag.hybrid._semantic", return_value=[]), patch(
            "videomind.rag.hybrid.rank_documents",
            side_effect=lambda q, docs: [i for i, text in enumerate(docs) if "实测" in text][:5],
        ):
            result = search(rows, "显卡功耗", expand=False)
        self.assertIn(rows[-3], result.hits)
        self.assertIn(rows[-2], result.hits)
        self.assertNotIn(rows[-1], result.hits)
        self.assertLessEqual(len(result.hits), 8)

    def test_range_ocr_tail_is_not_truncated_to_first_page(self):
        from types import SimpleNamespace

        from videomind.context.session import ToolContext

        row = SimpleNamespace(id=uuid4(), task_id=uuid4(), status="READY", duration_ms=160000,
                              current_stage=None, title="OCR", error_message=None)
        ctx = ToolContext(uuid4(), question="能辨认出数据源范围吗？", pinned={})
        data = segment("OCR", 148000, "单元格 " * 800 + "数据源范围 $A$1:$I$543")
        with patch.object(ctx, "lookup", return_value=([data], None)):
            text = ctx._read(row, "", 146000, 152000, "OCR")
        self.assertIn("$A$1:$I$543", text)
        self.assertLessEqual(len(ctx.seen["S0001"].text), 1200)
        self.assertEqual(ctx.refs["S0001"]["start_ms"], 148000)

    def test_sparse_asr_does_not_displace_late_visual_actions(self):
        from videomind.workflow.analyzer import visual_timeline

        rows = [segment("FRAME_DESCRIPTION", t, f"动作 {t}") for t in [*range(0,20000,500),50000,89000]]
        rows += [segment("ASR", 34000, "The."), segment("OCR", 89000, "END")]
        selected = visual_timeline(rows, 90000, 6)
        self.assertTrue(selected)
        self.assertIn(rows[-3], selected)
        self.assertIn(rows[-1], selected)
        self.assertIn(rows[-2], selected)
        self.assertEqual(len([r for r in selected if r[1] == "FRAME_DESCRIPTION"]),6)
        self.assertIsNone(visual_timeline(rows+[segment("SUBTITLE",30000,"重要口述")],90000,6))

    def test_screen_between_speech_fragments_is_not_a_word(self):
        rows = [segment("ASR", 0, "注意功"), segment("OCR", 500, "图表"),
                segment("ASR", 1000, "耗情况")]
        self.assertEqual(search(rows, "功耗", hybrid=False, expand=False).hits, [rows[0], rows[2]])
        self.assertFalse(search(rows, "功图", hybrid=False).hits)

    def test_voice_and_screen_neighbors_respect_time_gaps(self):
        rows = [segment("ASR", 0, "功耗是多少？"), segment("OCR", 700, "3.2 W"),
                segment("SUBTITLE", 1200, "测试结果在这里"),
                segment("ASR", 25000, "下一题我们讲温度"), segment("OCR", 26000, "4 W")]
        hits = with_neighbors(rows[:1], rows)
        self.assertCountEqual(hits, rows[:3])
        self.assertEqual(hits[0], rows[0])
        self.assertNotIn(rows[1], with_neighbors([rows[3]], rows))
        self.assertNotIn(rows[0], with_neighbors([rows[3]], rows))
        self.assertEqual(with_neighbors([rows[1]], rows, limit=1), [rows[1]])

    def test_question_answer_is_beyond_three_short_fragments(self):
        rows = [segment("ASR", i*1000, t) for i, t in enumerate(
            ("先怎么处理？", "先把", "这一块", "翻过来", "切开。", "另一个话题。"))]
        self.assertEqual(with_neighbors(rows[:1], rows), rows[:5])
        self.assertNotIn(rows[4], with_neighbors(rows[:1], rows[:4]))

    def test_visual_hit_pairs_with_same_frame_and_nearby_speech(self):
        rows = [segment("ASR", 0, "读数"), segment("OCR", 300, "图标题"),
                segment("FRAME_DESCRIPTION", 300, "折线图"), segment("OCR", 400, "其他内容"),
                segment("ASR", 4500, "另一句")]
        self.assertCountEqual(with_neighbors([rows[2]], rows), rows[:3])

    def test_long_ocr_keeps_relevant_matrix_in_reranking_and_hits(self):
        matrix = "matrix = [[1, -3], [0, 4]]"
        rows = [segment("ASR", 0, "矩阵 matrix"), segment("OCR", 50, "无关内容\n" * 320 + matrix)]
        with patch("videomind.rag.hybrid._semantic", return_value=[]), patch(
            "videomind.rag.hybrid.rank_documents", return_value=[0, 1]
        ) as rank:
            result = search(rows, "matrix")
        self.assertIn(matrix, "".join(rank.call_args.args[1]))
        screen, = [r for r in result.hits if r[1] == "OCR"]
        self.assertEqual(screen[:4], rows[1][:4])
        self.assertLessEqual(len(screen[4]), 1200)
        self.assertIn(matrix, screen[4])
