"""本批修改的回归用例：意图降级、ASR 型号/参数量容错、当前视频。"""

import unittest
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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

    def test_time_range_does_not_override_planned_mode(self):
        plan = self.plan("02:00 到 04:30 左右主要讲了什么？", "visual")
        self.assertEqual(plan.mode, "visual")

    def test_spatial_terms_do_not_override_planned_mode(self):
        plan = self.plan("约10:00，盛液体的容器与沟槽及人物如何相对摆放？", "fact")
        self.assertEqual((plan.mode, plan.point), ("fact", None))

    def test_real_visual_question_is_kept(self):
        plan = self.plan("00:20 处的画面里有什么？屏幕上的文字是什么？", "visual")
        self.assertEqual(plan.mode, "visual")

    def test_english_visual_kept_and_other_modes_untouched(self):
        self.assertEqual(self.plan("What text is on the screen at 01:00?", "visual").mode, "visual")
        self.assertEqual(self.plan("02:00 到 04:30 讲了什么？", "fact").mode, "fact")

    def test_video_state_questions_follow_plan(self):
        for question in ("目前我们分析的是哪个视频", "当前是哪个视频", "会话里有哪些视频", "视频列表", "视频进度"):
            for guessed in ("chat", "knowledge", "feedback"):
                with self.subTest(question=question, guessed=guessed):
                    self.assertEqual(self.plan(question, guessed).mode, guessed)
        self.assertEqual(self.plan("你好", "chat").mode, "chat")
        self.assertEqual(self.plan("这个视频讲了什么", "chat").mode, "chat")


class CurrentVideoAnswerTests(unittest.TestCase):
    def setUp(self):
        from uuid import uuid4

        from videomind.context.session import ToolContext
        from videomind.storage.models import SessionVideo

        self.rows = [
            SessionVideo(uuid4(), title, 60000 * (i + 1), uuid4(), "READY", "READY", None, "LOCAL", i == 2)
            for i, title in enumerate(("视频甲", "视频乙", "羽毛球校队面试"))
        ]
        self.ctx = ToolContext(uuid4(), self.rows[2].id)
        self.ctx.videos = lambda: self.rows

    def test_current_video_question_answers_only_selected(self):
        for question in ("目前我们分析的是哪个视频", "当前是哪个视频", "现在分析的是哪段视频？"):
            self.ctx.question = question
            answer = self.ctx.video_list_answer(current_only=True)
            self.assertIn("视频 3", answer)
            self.assertIn("羽毛球校队面试", answer)
            self.assertNotIn("视频甲", answer)
            self.assertNotIn("视频乙", answer)

    def test_list_question_still_lists_everything(self):
        for question in ("目前已经解析的视频有什么", "当前会话有哪些视频", "视频列表"):
            self.ctx.question = question
            answer = self.ctx.video_list_answer()
            for title in ("视频甲", "视频乙", "羽毛球校队面试"):
                self.assertIn(title, answer)
