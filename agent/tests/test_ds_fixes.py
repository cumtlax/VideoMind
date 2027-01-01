"""本批修改的回归用例：意图降级、ASR 型号/参数量容错、当前视频。"""

import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from videomind.core.claims import check_numbers
from videomind.core.planner import plan_turn
from videomind.runtime.model import MeteredModel, Usage


class PlannerFixTests(unittest.TestCase):
    def plan(self, question, mode):
        model = Mock()
        model.invoke.return_value = AIMessage(content=f'{{"mode":"{mode}","query":"","video":0}}')
        messages = [
            SystemMessage(content="system"),
            HumanMessage(content="1. 示例视频"),
            HumanMessage(content=question),
        ]
        return plan_turn(MeteredModel(model, Usage()), question, messages)

    def test_time_range_content_question_is_not_visual(self):
        plan = self.plan("02:00 到 04:30 左右主要讲了什么？", "visual")
        self.assertEqual(plan.mode, "standard")

    def test_spatial_question_at_explicit_time_requires_frame(self):
        plan = self.plan("约10:00，盛液体的容器与沟槽及人物如何相对摆放？", "fact")
        self.assertEqual((plan.mode, plan.point), ("visual", 600))

    def test_real_visual_question_is_kept(self):
        plan = self.plan("00:20 处的画面里有什么？屏幕上的文字是什么？", "visual")
        self.assertEqual(plan.mode, "visual")

    def test_english_visual_kept_and_other_modes_untouched(self):
        self.assertEqual(self.plan("What text is on the screen at 01:00?", "visual").mode, "visual")
        self.assertEqual(self.plan("02:00 到 04:30 讲了什么？", "fact").mode, "fact")

    def test_video_state_questions_force_operation(self):
        for question in ("目前我们分析的是哪个视频", "当前是哪个视频", "会话里有哪些视频", "视频列表", "视频进度"):
            for guessed in ("chat", "knowledge", "feedback"):
                with self.subTest(question=question, guessed=guessed):
                    self.assertEqual(self.plan(question, guessed).mode, "operation")
        self.assertEqual(self.plan("你好", "chat").mode, "chat")
        self.assertEqual(self.plan("这个视频讲了什么", "chat").mode, "chat")


class ASRSizeNumberTests(unittest.TestCase):
    def test_merged_model_size_names_pass(self):
        check_numbers("千问 3 1.7B 在实验中表现如何", ["斯坦福团队在千问31.7b上实测发现"])
        check_numbers("千问 2.5 3B 的总分只差一个百分点", ["在千问2.53B的GSM8K测试里，两者总分只差一个百分点"])
        check_numbers("Qwen3-1.7B 的实测", ["斯坦福团队在千问31.7b上实测发现"])
        check_numbers("1.7B 模型", ["斯坦福团队在千问31.7b上实测发现"])

    def test_strict_checks_still_hold(self):
        for answer, quote in [
            ("GPT-4", "GPT-2"),
            ("GPT-4", "4种方法"),
            ("GPT-4", "-4"),
            ("GPT-4", "GPT-4o"),
            ("-4", "4"),
            ("5%", "5"),
            ("5万元", "5元"),
            ("2", "GPT-2"),
            ("千问 3 1.7B 贵 5 万元", "斯坦福团队在千问31.7b上实测发现"),
            ("Qwen3", "Qwen3.5"),
        ]:
            with self.subTest(answer=answer, quote=quote), self.assertRaises(ValueError):
                check_numbers(answer, [quote])

    def test_english_spoken_versions_unchanged(self):
        for spoken, version in [("GPT four", "GPT-4"), ("gpt2", "GPT-2"), ("GPT two", "GPT-2")]:
            check_numbers(version, [spoken])


class MathAndASRNumberTests(unittest.TestCase):
    def test_complexity_and_code_notation_pass(self):
        check_numbers(
            "时间复杂度 O(n²)，空间复杂度 O(n²)，每个状态 O(1)",
            ["状态有ON方个，每个状态只需要O1的时间计算，所以时间复杂度是ON平方"],
        )
        check_numbers(
            "1. 剪视频 2. 编译代码 3. 3D渲染",
            ["测报性能的永远是那些剪视频编译代码，三D渲染这三样"],
        )
        check_numbers(
            "i 从大到小、j 从小到大：dp[i][j] = dp[i+1][j-1] + 2",
            ["由于我们需要从FI加1转移到FI"],
        )

    def test_business_numbers_still_strict(self):
        for answer, quote in [("5万元", "5元"), ("5%", "5"), ("有 3 个步骤", "一共有三样")]:
            with self.subTest(answer=answer, quote=quote), self.assertRaises(ValueError):
                check_numbers(answer, [quote])


class CurrentVideoAnswerTests(unittest.TestCase):
    def setUp(self):
        from uuid import uuid4

        from videomind.context.session import ToolContext
        from videomind.storage.models import SessionVideo

        self.rows = [
            SessionVideo(uuid4(), title, 60000 * (i + 1), uuid4(), "READY", "READY", 1, 1, None, [[0, 60000]], "LOCAL", i == 2)
            for i, title in enumerate(("视频甲", "视频乙", "羽毛球校队面试"))
        ]
        self.ctx = ToolContext(uuid4(), self.rows[2].id)
        self.ctx.videos = lambda: self.rows

    def test_current_video_question_answers_only_selected(self):
        for question in ("目前我们分析的是哪个视频", "当前是哪个视频", "现在分析的是哪段视频？"):
            self.ctx.question = question
            answer = self.ctx.video_list_answer()
            self.assertIn("视频 3", answer)
            self.assertIn("羽毛球校队面试", answer)
            self.assertNotIn("视频甲", answer)
            self.assertNotIn("视频乙", answer)

    def test_agent_answers_current_video_without_model(self):
        from unittest.mock import Mock

        from videomind.core.agent import VideoAgent

        model = Mock()
        result = VideoAgent(model, self.ctx).ask("目前我们分析的是哪个视频")
        self.assertIn("视频 3", result)
        self.assertIn("羽毛球校队面试", result)
        self.assertNotIn("视频甲", result)
        model.invoke.assert_not_called()
        model.bind_tools.assert_not_called()

    def test_list_question_still_lists_everything(self):
        for question in ("目前已经解析的视频有什么", "当前会话有哪些视频", "视频列表"):
            self.ctx.question = question
            answer = self.ctx.video_list_answer()
            for title in ("视频甲", "视频乙", "羽毛球校队面试"):
                self.assertIn(title, answer)
