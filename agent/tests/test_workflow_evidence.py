"""跨片归属、实验边界与多问点回归。"""
import unittest

from videomind.core.assembly import _grounded_comparison, evidence_conclusion
from videomind.core.claims import (
    check_numbers,
    stage_candidates,
    validate,
    values,
)
from videomind.core.constraints import OutputLimits, question_parts
from videomind.core.facts import table_candidates
from videomind.video.boundaries import topic_span
from videomind.video.media import Cue


class AttributionTests(unittest.TestCase):
    def test_numeric_source_and_negative_boundary(self):
        question = "第一段视频里电池能量密度是 800 瓦时每升吗？"
        facts = {1:"未核实 800 Wh/L", 2:"实测 1800 Wh/L", 3:"标称 800 Wh/L (01:12)"}
        result = evidence_conclusion(question, facts, ())
        self.assertIn("视频 3", result)
        self.assertIn("尚未核实", result)
        self.assertIn("01:12", result)
        self.assertNotIn("视频 2", result)
        self.assertEqual(evidence_conclusion(question, {2:facts[2]}, ()), "")

    def test_scope_numbers_are_not_values(self):
        facts = {1:"实测功耗 55 W", 2:"实测功耗 65 W"}
        basis = {"1":[1], "2":[1]}
        self.assertTrue(_grounded_comparison("视频1实测55 W，视频2实测65 W", basis, facts))
        self.assertFalse(_grounded_comparison("视频1实测65 W", basis, facts))
        self.assertFalse(_grounded_comparison("视频3实测55 W", basis, facts))

    def test_choice_keeps_verified_priority(self):
        result = evidence_conclusion("怎么选？", {1:"噪点偏多", 2:"噪点尚未核实"}, ("噪点","续航"))
        self.assertIn("视频 1", result)
        self.assertIn("推断", result)
        self.assertNotIn("视频 2", result)

    def test_benchmark_does_not_mix_or_invent(self):
        question = "第二段里飞车测试的温度是多少？甲和乙呢？"
        seen = {f"S{i}":Cue(f"S{i}",t,t+2,text) for i,(t,text) in enumerate([
            (1,"飞车的帧率"), (10,"甲和乙分别来到42.1和414.6摄氏度。"),
            (15,"换到另一款游戏"), (22,"甲达到40.6摄氏度。")])}
        def claim(answer, key):
            return {"answer":answer,"sources":[{"id":key,"quote":seen[key].text}]}
        good = claim("甲为42.1℃", "S1")
        validate(good, seen, question=question)
        for bad in [claim("乙为414.6℃","S1"),claim("甲为40.6℃","S3"),claim("乙为42.1℃","S1"),
                    claim("乙为41.6℃","S1")]:
            with self.assertRaises(ValueError):
                validate({"claims":[good,bad]}, seen, question=question)

    def test_ambiguous_topic_does_not_filter(self):
        self.assertIsNone(topic_span("飞车测试温度",[(0,"飞车"),(8,"再次飞车")]))
        self.assertIsNone(topic_span("飞车和赛车测试温度",[(0,"飞车和赛车")]))

    def test_checklist_preserves_user_question(self):
        self.assertTrue(OutputLimits.read("报告举了哪两个例子？").multiple)
        self.assertEqual(question_parts("给了哪些建议？为什么这样做？"), ["给了哪些建议","为什么这样做"])

    def test_ocr_uses_unique_base_name_and_metric(self):
        text = ("《赛车》\n条件：标准\n\n|机型|低帧|机身温度|\n|---|---|---|\n"
                "|星河 X (普通模式)|42.5|43.5°C|\n|银河 Plus (加速模式)|41.6|44.3°C|")
        def run(answer, table=text):
            return validate({"answer":answer,"sources":[{"id":"F1"}]},
                            {"F1":Cue("F1",10,10,table)},question="赛车测试温度是多少？")
        run("星河X机身温度43.5℃")
        run("银河 Plus 44.3℃")
        with self.assertRaises(ValueError):
            run("星河X 42.5℃")
        with self.assertRaises(ValueError):
            run("星河X 44.3℃")
        with self.assertRaises(ValueError):
            run("星河X 43.5℃", text.replace("银河 Plus", "星河 X"))

    def test_compound_duration_is_one_value(self):
        self.assertEqual(values("一共1小时28分钟"), values("88分钟"))
        self.assertNotEqual(values("1小时，另用28分钟"), values("88分钟"))
        self.assertNotEqual(values("1小时28分钟"),values("28分钟"))

    def test_spoken_range_in_translation(self):
        quote = ["It drops by two to three degrees Fahrenheit."]
        check_numbers("下降2到3华氏度", quote)
        with self.assertRaises(ValueError):
            check_numbers("下降2到4华氏度", quote)
        with self.assertRaises(ValueError):
            check_numbers("下降2到3华氏度", ["twenty-two to three degrees"])

    def test_spoken_display_spec(self):
        check_numbers("屏幕为1.5K", ["是一点五K屏幕"])
        with self.assertRaises(ValueError):
            check_numbers("屏幕为2K", ["是一点五K屏幕"])

    def test_visual_temperature_recovery(self):
        question = "赛车测试温度是多少？其他两款呢？"
        table = ("《赛车》\n条件：标准\n\n|机型|低帧|机身温度|\n|---|---|---|\n"
                 "|星河 X (普通模式)|42.5|43.5°C|\n|银河 Plus (加速模式)|41.6|44.3°C|")
        seen = {"S1": Cue("S1",1,5,"赛车中出现异常的443摄氏度"),"F2":Cue("F2",3,3,table)}
        claims = table_candidates(question, seen)
        answer,_ = validate({"claims":claims},seen,question=question)
        self.assertIn("43.5°C",answer)
        self.assertIn("44.3°C",answer)
        self.assertNotIn("41.6",answer)
        self.assertFalse(table_candidates("飞车测试温度",seen))
        self.assertFalse(table_candidates(question,dict(seen,F3=seen["F2"])))

    def test_stage_time_split_across_consecutive_captions(self):
        a, b = "完成校准，", "耗时35分钟，最终检查结束，用时1小时12分钟。"
        seen = {"S1":Cue("S1",1,3,a), "S2":Cue("S2",3,8,b)}
        refs = [{"id":key,"quote":cue.text} for key,cue in seen.items()]
        data = {"claims":[{"answer":"完成校准耗时35分钟","sources":refs},
                          {"answer":"检查结束用时1小时12分钟","sources":refs[1:]}]}
        validate(data,seen)
        extracted = stage_candidates("完成校准用时多久？", seen)
        for claim in extracted:
            for ref in claim["sources"]:
                ref["quote"] = seen[ref["id"]].text
        self.assertEqual(len(extracted), 2)
        validate({"claims":extracted},seen)
        self.assertFalse(stage_candidates("其他任务用时多久？",seen))
        with self.assertRaises(ValueError):
            validate(data,dict(seen,S2=Cue("S2",9,11,b)))

    def test_comparison_keeps_measured_units_separate(self):
        facts = {1:"充电功率为50瓦", 2:"续航50分钟", 3:"有线最高65W"}
        answer = evidence_conclusion("各有多少瓦？", facts, ())
        self.assertIn("视频 1", answer)
        self.assertIn("视频 3", answer)
        self.assertNotIn("视频 2", answer)
