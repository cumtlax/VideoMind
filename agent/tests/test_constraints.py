import unittest

from videomind.core.constraints import OutputLimits
from videomind.generation.overview import present
from videomind.video.media import Cue


class ConstraintTests(unittest.TestCase):
    def test_limits(self):
        limits = OutputLimits.read("用一句话，不超过15个字")
        self.assertEqual(limits.chars, 15)
        self.assertTrue(limits.error("甲" * 16))
        self.assertTrue(limits.error("一。二。"))
        self.assertFalse(limits.error("一。"))
        self.assertEqual(OutputLimits.read("15字以内").chars, 15)
        self.assertEqual(OutputLimits.read("限制15字节").chars, 0)
        self.assertFalse(OutputLimits.read("整理成表格").error("|甲|乙|\n|---|---|\n|1|2|"))
        limits = OutputLimits.read("整理成三行表格告诉我")
        self.assertTrue(limits.table and limits.table_rows == 3)
        self.assertFalse(limits.error("|甲|乙|\n|---|---|\n|1|2|\n|3|4|\n|5|6|"))
        self.assertTrue(limits.error("|甲|乙|\n|---|---|\n|1|2|"))
        self.assertTrue(limits.error("甲是乙"))

    def test_exact_list_size(self):
        limits = OutputLimits.read("列出三条建议")
        self.assertEqual(limits.items, 3)
        self.assertFalse(limits.error("- A\n- B\n- C"))
        self.assertTrue(limits.error("- A\n- B"))
        self.assertFalse(OutputLimits.read("给我两个值得回看的时间点").items)

    def test_mixed_question(self):
        limits = OutputLimits.read("哪个时间段？泡多久？")
        self.assertTrue(limits.playback and limits.duration)
        self.assertTrue(OutputLimits.read("点击菜单上的哪个按钮").toolbar)
        self.assertTrue(OutputLimits.read("原神测试的温度是多少？红米和 iQOO 呢？").multiple)
        self.assertFalse(OutputLimits.read("右键点击菜单").toolbar)

    def test_summary_count_uses_distinct_real_anchors(self):
        cues = {f"S{i}": Cue(f"S{i}", i*20, i*20+2, "片段") for i in range(1,5)}
        data = {"claims":[{"answer": "示例", "sources":[{"id":key}]} for key in cues]}
        count = OutputLimits.read("给我两个值得回看的时间点").points
        self.assertEqual(count, 2)
        result = present(data, cues, count=count)
        self.assertEqual(result.markdown.count("- `"), 2)
        self.assertEqual(len(result.claims), 4)
        self.assertIn("仅能核实", present(data, cues, count=5).markdown)
