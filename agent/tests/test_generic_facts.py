"""以不同领域的材料验证通用数值和引用约束。"""

import unittest

from videomind.core.claims import check_numbers, validate_claim
from videomind.core.comparison import _claims
from videomind.core.constraints import OutputLimits
from videomind.core.evidence import _ambiguous_times
from videomind.core.facts import (
    bind_fact,
    measurements,
    needs_confirmation,
    table_facts,
)
from videomind.video.boundaries import topic_span
from videomind.video.media import Cue


class GenericFactsTests(unittest.TestCase):
    def assess(self, question, answer, text, **extra):
        return validate_claim(
            dict(answer=answer, sources=[{"id": "S1", "quote": text}], **extra),
            {"S1": Cue("S1", 1, 3, text)},
            question,
        )

    def test_furnace_temperature_is_not_anomaly(self):
        text = "加热炉温度为630摄氏度"
        self.assertFalse(needs_confirmation(Cue("S1", 1, 3, text)))
        self.assess("设备温度是多少？", "加热炉温度为630℃", text)

    def test_cross_subject_single_sentence(self):
        text = "甲仓重量为15kg，乙仓重量为28kg。"
        self.assess("甲仓的重量？", "甲仓重量为15公斤", text)
        with self.assertRaises(ValueError):
            self.assess("甲仓的重量？", "甲仓重量为28公斤", text)

    def test_parallel_units(self):
        text = "东站与西站分别为12和15公里。"
        self.assess("两站各多远？", "西站15km", text)
        with self.assertRaises(ValueError):
            self.assess("两站各多远？", "西站12km", text)

    def test_evidence_identity_is_not_supplied_by_model(self):
        c = Cue("S2", 125, 126, "冷藏时甲仓重量为15kg")
        row = {
            "text": "冷藏时甲仓重量为15公斤",
            "subject": "甲仓",
            "attribute": "重量",
            "condition": "冷藏",
            "value": "15",
            "unit": "公斤",
            "source_id": "S99",
            "timestamp": 300,
        }
        fact = bind_fact(row, [c])
        self.assertEqual((fact.source_id, fact.timestamp, fact.unit), ("S2", 125, "kg"))
        for field, other in [
            ("subject", "乙仓"),
            ("condition", "常温"),
            ("unit", "km"),
            ("value", 16),
            ("attribute", "距离"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                bind_fact(dict(row, **{field: other}), [c])

    def test_structured_single_video_subject(self):
        text = "白天甲线延迟为15ms，夜间乙线延迟为32ms"
        self.assess(
            "白天延迟",
            "白天甲线延迟为15ms",
            text,
            subject="甲线",
            attribute="延迟",
            condition="白天",
            value="15",
            unit="ms",
        )
        with self.assertRaises(ValueError):
            self.assess(
                "白天延迟",
                "白天甲线延迟为32ms",
                text,
                subject="甲线",
                attribute="延迟",
                condition="白天",
                value="32",
                unit="ms",
            )

    def test_cross_cue_join_cannot_invent_fact(self):
        cues = {
            1: Cue("S1", 0, 1, "甲站距离12公里"),
            2: Cue("S2", 1, 2, "乙站距离25公里"),
        }
        bad = {
            "field": "距离",
            "text": "甲站距离25公里",
            "subject": "甲站",
            "attribute": "距离",
            "value": 25,
            "unit": "公里",
            "ids": [1, 2],
        }
        self.assertEqual(list(_claims([bad], cues, "距离")), [])

    def test_inventory_table(self):
        text = "|批次|净重(kg)|毛重(kg)|\n|---|---|---|\n|甲批|10|12|\n|乙批|22|24|"
        rows = [f for f in table_facts(Cue("F1", 1, 1, text)) if "净重" in f.attribute]
        self.assertEqual(len(rows), 2)
        self.assess("净重", "甲批净重10kg", text)
        for answer in ("甲批净重12kg", "甲批净重22kg", "甲批净重10公里"):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                self.assess("净重", answer, text)

    def test_ambiguous_columns_do_not_supply_candidates(self):
        text = (
            "|场地|最低气压(kPa)|最高气压(kPa)|\n|---|---|---|\n|甲|91|99|\n|乙|84|94|"
        )
        with self.assertRaises(ValueError):
            bind_fact({"text": "甲气压91kPa", "subject":"甲", "attribute":"气压",
                       "value":91, "unit":"kPa"}, [Cue("F1", 1, 1, text)])

    def test_long_topic_no_arbitrary_cutoff(self):
        speech = [(0, "室外方案"), (86000, "这一阶段耗时"), (96000, "切换到室内方案")]
        self.assertEqual(topic_span("室外方案实验结果", speech), (0, 96000))
        self.assertIsNone(topic_span("室外方案实验结果", speech[:-1]))

    def test_time_windows_are_contiguous(self):
        self.assertEqual(
            OutputLimits.read("开头、中间和结尾").ranges(10001),
            [("开头", 0, 3333), ("中间", 3333, 6667), ("结尾", 6667, 10001)],
        )

    def test_unseen_versions(self):
        check_numbers("Orion-7", ["Orion 7"])
        for text in ("Nebula-7", "Orion-7.2", "7个对象"):
            with self.assertRaises(ValueError):
                check_numbers("Orion-7", [text])

    def test_same_quantity_not_same_unit(self):
        self.assertEqual(measurements("距离12公里"), measurements("12 km"))
        self.assertNotEqual(measurements("压力12kPa"), measurements("12kg"))

    def test_same_number_wrong_unit_without_structured_fields(self):
        with self.assertRaises(ValueError):
            self.assess("长度多少？", "长度为12米", "长度为12毫米")

    def test_structured_row_condition_is_required_when_ambiguous(self):
        cue = Cue(
            "F5",
            32,
            32,
            "《干燥》\n|对象|长度(mm)|\n|---|---|\n|甲|20|\n《浸泡》\n|对象|长度(mm)|\n|---|---|\n|甲|21|",
        )
        row = {
            "text": "浸泡甲长度21毫米",
            "condition": "浸泡",
            "subject": "甲",
            "attribute": "长度",
            "value": 21,
            "unit": "mm",
        }
        self.assertEqual(bind_fact(row, [cue]).source_id, "F5")
        with self.assertRaises(ValueError):
            bind_fact(dict(row, condition=""), [cue])
        with self.assertRaises(ValueError):
            bind_fact(dict(row, condition="干燥", text="干燥甲长度21毫米"), [cue])

    def test_question_column_disambiguates_same_unit(self):
        text = "|对象|最小值(ms)|最大值(ms)|\n|---|---|---|\n|甲|5|10|"
        self.assess("甲最小值多少？", "甲为5ms", text)
        with self.assertRaises(ValueError):
            self.assess("甲最小值多少？", "甲为10ms", text)

    def test_digit_boundary_is_not_outlier(self):
        self.assertFalse(
            needs_confirmation(Cue("S1", 0, 1, "甲和乙分别为9.9和10.1公斤"))
        )

    def test_swapped_order_of_two_numbers(self):
        with self.assertRaises(ValueError):
            self.assess(
                "两组数据？", "东站与西站分别为15和12公里", "东站与西站分别为12和15公里"
            )

    def test_cannot_borrow_unit_from_a_different_row(self):
        text = "|对象|净重(kg)|\n|---|---|\n|甲|12|\n|乙|25|"
        self.assess("甲净重", "甲净重12公斤", text)
        with self.assertRaises(ValueError):
            self.assess("甲净重", "甲净重25公斤", text)

    def test_version_conflict_requires_same_task_and_time(self):
        seen = {
            "S1": Cue("S1", 0, 2, "处理器6.24小时"),
            "S2": Cue("S2", 1, 2, "6.2版 4小时"),
        }
        refs = {
            "S1": {"video_id": "v", "task_id": "t", "type": "ASR"},
            "S2": {"video_id": "v", "task_id": "t", "type": "OCR"},
        }
        self.assertEqual(list(_ambiguous_times("S1", seen, refs)), ["6.24小时"])
        refs["S2"]["task_id"] = "older"
        self.assertEqual(list(_ambiguous_times("S1", seen, refs)), [])
        refs["S2"]["task_id"] = "t"
        seen["S2"] = Cue("S2", 5, 6, "6.2版 4小时")
        self.assertEqual(list(_ambiguous_times("S1", seen, refs)), [])

    def test_legitimate_decimal_duration_remains_usable(self):
        cue = Cue("S1", 0, 2, "数据库5.03小时完成了备份")
        self.assertEqual(
            list(_ambiguous_times("S1", {"S1": cue}, {"S1": {"type": "ASR"}})), []
        )
