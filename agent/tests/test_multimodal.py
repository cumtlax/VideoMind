"""独立的时间窗口、表格及引用校验回归，无需云端密钥。"""

import unittest
from unittest.mock import patch
from uuid import uuid4

from videomind.core.claims import validate, validate_claim
from videomind.rag.chunking import with_neighbors
from videomind.rag.hybrid import search
from videomind.video.media import Cue
from videomind.video.tables import normalize_ocr, table_excerpt, tables


def segment(kind, start, text):
    return (uuid4(), kind, start, start + (900 if kind in {"ASR", "SUBTITLE"} else 1), text)


class RetrievalTests(unittest.TestCase):
    def test_short_object_and_units_rescue_distant_irregular_ocr(self):
        raw = ("<table><tr><th>准备</th><th>调味</th></tr>"
               "<tr><td>生姜</td><td>食用盐(约1克)</td></tr>"
               "<tr><td>食用盐(30克)</td></tr></table>")
        rows = [segment("ASR", 0, "加入适量的食用盐"), segment("OCR", 270840, raw)]
        result = search(rows, "视频明确说了放多少克盐吗？请区分原话和估计。", hybrid=False, expand=False)
        self.assertEqual({r[1] for r in result.hits}, {"ASR", "OCR"})
        text = next(r[4] for r in result.hits if r[1] == "OCR")
        self.assertIn("食用盐(约1克)", text)
        self.assertIn("食用盐(30克)", text)
        self.assertNotIn("<td>", text)
        self.assertFalse(list(tables(text)))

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

        row = SimpleNamespace(id=uuid4(), task_id=uuid4(), status="READY")
        ctx = ToolContext(uuid4(), question="能辨认出数据源范围吗？", subtask=True, pinned={})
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

    def test_voice_and_screen_neighbors_respect_topic_and_gaps(self):
        rows = [segment("ASR", 0, "功耗是多少？"), segment("OCR", 700, "3.2 W"),
                segment("SUBTITLE", 1200, "测试结果在这里"),
                segment("ASR", 2500, "下一题我们讲温度"), segment("OCR", 2600, "4 W")]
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

    def test_replay_only_extends_to_visible_continuation(self):
        from videomind.context.session import ToolContext
        from videomind.core.evidence import _replay_end

        ctx = ToolContext(uuid4())
        anchor = {"video_id":"v", "task_id":"t", "type":"ASR", "start_ms":30000, "end_ms":41500}
        for k, a, b, text in (("S2", 41500, 44200, "接着洗净"), ("S3", 44200, 48105, "刮干净。"),
                               ("S4", 48105, 49000, "下一题。"), ("S5", 47000, 49200, "其他任务")):
            ctx.refs[k] = dict(anchor, start_ms=a, end_ms=b, task_id="other" if k == "S5" else "t")
            ctx.seen[k] = Cue(k, a/1000, b/1000, text)
        self.assertEqual(_replay_end(ctx, ctx.seen, [anchor], 30000, 41500), 48105)
        self.assertEqual(_replay_end(ctx, {"S2":ctx.seen["S2"]}, [anchor], 30000, 41500), 44200)
        self.assertEqual(anchor["end_ms"], 41500)

    def test_long_table_reranks_and_returns_header_and_last_row(self):
        table = "|产品|平均功耗(mW)|\n|---|---|\n" + "".join(f"|测试设备{i}|3100|\n" for i in range(150))
        table += "|远端设备|4561.76|"
        rows = [segment("ASR", 0, "远端设备"), segment("OCR", 50, table)]
        with patch("videomind.rag.hybrid._semantic", return_value=[]), patch(
            "videomind.rag.hybrid.rank_documents", return_value=[0, 1]
        ) as rank:
            result = search(rows, "远端设备")
        self.assertIn("4561.76", "".join(rank.call_args.args[1]))
        screen, = [r for r in result.hits if r[1] == "OCR"]
        self.assertEqual(screen[:4], rows[1][:4])
        self.assertLessEqual(len(screen[4]), 1200)
        self.assertIn("|产品|平均功耗(mW)|", screen[4])
        self.assertIn("|远端设备|4561.76|", screen[4])


class TableTests(unittest.TestCase):
    table = """|游戏|平均功耗(mW)|平均帧率(FPS)|最高温度(℃)|分辨率|
|---|---|---|---|---|
|王者荣耀|3213.98|119.66|37.1| |
|绝区零|4380.79|59.19|40.6|1956×900|
|原神|4561.76|59.78|42.9|883P|"""

    def check(self, answer, *, quote=None, question="", text=None):
        source = {"id": "S0001", "quote": quote or text or self.table}
        return validate_claim({"answer": answer, "sources": [source]},
                              {"S0001": Cue("S0001", 151, 151.001, text or self.table)}, question)

    def test_markup_preserves_labels_blank_cells_and_entities(self):
        raw = "标题<table><tr><th>对象</th><th>帧率</th><th>功耗</th></tr>" \
              "<tr><td>A&amp;B</td><td></td><td>3.21 W</td></tr></table>备注"
        result = normalize_ocr(raw)
        self.assertIn("标题", result)
        self.assertIn("备注", result)
        header, cells, *_ = next(tables(result))
        self.assertEqual(header, ["对象", "帧率", "功耗"])
        self.assertEqual(cells, ["A&B", "", "3.21 W"])
        self.assertEqual(normalize_ocr(result), result)
        merged = raw.replace("<th>", '<th colspan="2">')
        self.assertEqual(normalize_ocr(merged), merged)
        self.assertIsNone(table_excerpt("无表格", set(), 80))

    def test_power_conversion_is_bound_to_one_row(self):
        self.check("原神平均功耗约 4.56 W，平均帧率为59.78 FPS。")
        self.check("王者荣耀平均功耗约3.21瓦。")
        self.check("原神分辨率883P。")
        self.check("平均功耗4.56W", question="原神功耗多少？")
        for wrong in ("原神功耗约 3.21W", "王者荣耀功耗约 4.56W", "原神功耗3213.98 mW",
                      "原神平均帧率42.9 FPS", "原神平均帧率59.19", "原神最高温度59.78℃",
                      "王者荣耀和原神功耗分别为4.56 W、3.21 W", "原神平均功耗4561.76 W"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.check(wrong)

    def test_duration_column_inherits_units_without_borrowing_across_rows(self):
        text = "|工序|时长（分钟）|\n|---|---|\n|浸泡|3|\n|炖煮|60|"
        self.check("浸泡180秒", text=text)
        self.check("炖煮1小时", text=text)
        with self.assertRaises(ValueError):
            self.check("浸泡60分钟", text=text)
        data = {"claims": [
            {"answer": "浸泡3分钟", "subject":"浸泡", "sources":[{"id":"S1","quote":text}]},
            {"answer": "炖煮1小时", "subject":"炖煮", "sources":[{"id":"S1","quote":text}]},
        ]}
        validate(data, {"S1":Cue("S1", 0, 1, text)})

    def test_identical_device_in_two_different_tables(self):
        text = ("《甲游戏》30分钟\n|机型|平均帧率|最低帧率|\n|---|---|---|\n|同款手机|59|48|\n\n"
                "《乙游戏》30分钟\n|机型|平均帧率|最低帧率|\n|---|---|---|\n|同款手机|52|40|")
        for sample in (text, table_excerpt(text, {"甲游戏"}, 300)):
            self.check("甲游戏平均帧率59 FPS", text=sample)
            for wrong in ("甲游戏平均帧率52 FPS", "甲游戏平均帧率48 FPS"):
                with self.assertRaises(ValueError):
                    self.check(wrong, text=sample)

    def test_short_quote_cannot_borrow_a_different_row(self):
        with self.assertRaises(ValueError):
            self.check("原神功耗3213.98 mW", quote="3213.98")
        with self.assertRaises(ValueError):
            self.check("平均帧率119.66 FPS", question="原神帧率？")
        with self.assertRaises(ValueError):
            self.check("原神功耗约4.56 W，日期为2030年")

    def test_frame_uses_table_instead_of_vlm_guess(self):
        cue = Cue("F1", 1, 1, "画面描述：原神平均功耗 3.21 W  OCR：\n" + self.table)
        with self.assertRaises(ValueError):
            validate_claim({"answer": "原神平均功耗 3.21 W", "sources": [{"id":"F1"}]}, {"F1": cue}, "")
