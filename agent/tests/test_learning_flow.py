"""S5 学习流程：案例候选核验、演示草稿、缺口补查与学习循环。"""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.tools import build_tools
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def ready_row(title="回溯算法", duration=60000):
    return SessionVideo(
        uuid4(), title, duration, uuid4(), "READY", "READY", 1, 1, None,
        [[0, duration]], "LOCAL", True,
    )


class LearningToolTests(unittest.TestCase):
    def setUp(self):
        self.row = ready_row()
        self.ctx = ToolContext(uuid4(), self.row.id, model=Mock())
        self.ctx.videos = lambda: [self.row]
        self.ctx.question = "用老师的例子演示一下"
        self.ctx.learning = True
        self.tools = {tool.name: tool for tool in build_tools(self.ctx)}
        self.ctx.record(self.row, "S0001", "SUBTITLE", 0, 8000)
        self.ctx.seen["S0001"] = Cue(
            "S0001", 0, 8,
            "数组是 [1, 3, 5, 7, 9]，要查找目标 9。写法：right = len(nums)，while left < right，right = mid。",
        )
        self.ctx.visible = {"S0001"}

    def extract(self, **args):
        payload = {"algorithm": "binary_search", "variant": "half_open",
                   "nums": [1, 3, 5, 7, 9], "target": 9, "source_ids": ["S0001"]}
        payload.update(args)
        return json.loads(self.tools["extract_example"].invoke(payload))

    def test_candidate_requires_visible_sources_and_matching_values(self):
        with self.assertRaises(ValueError):
            self.extract(source_ids=["S9999"])
        hidden = self.extract(nums=[1, 3, 5, 8])
        self.assertEqual(hidden["status"], "needs_input")
        self.assertEqual(hidden["missing"], ["8"])
        self.assertTrue(hidden["question"])
        missing = self.extract(nums=[1, 3, 5, 7, 11])
        self.assertEqual(missing["status"], "needs_input")
        self.assertIn("11", missing["missing"])
        self.assertNotIn("C1", self.ctx.learning_candidates)

    def test_wrong_video_task_and_hidden_cues_are_rejected(self):
        for key in ("video_id", "task_id"):
            ref = self.ctx.refs["S0001"]
            original, ref[key] = ref[key], str(uuid4())
            with self.assertRaises(ValueError):
                self.extract()
            ref[key] = original
        self.ctx.visible = set()
        with self.assertRaises(ValueError):
            self.extract()
        self.assertFalse(self.ctx.learning_candidates)

    def test_array_and_variant_not_just_number_membership(self):
        for text, nums in [
            ("全排列 used=[False]*3, nums=[1,2,3]", [3,2,1]),
            ("全排列 used 数组 nums=[-1,2,3]", [1,2,3]),
            ("全排列 交换法 nums=[1,2,3]", [1,2,3]),
        ]:
            self.ctx.seen["S0001"] = Cue("S0001", 0, 8, text)
            result = self.extract(algorithm="permutations", variant="used_array", nums=nums, target=None)
            self.assertNotEqual(result["status"], "verified")
        self.assertFalse(self.ctx.learning_candidates)

    def test_target_is_not_an_array_member_or_random_number(self):
        self.assertNotEqual(self.extract(target=3)["status"], "verified")
        self.assertNotEqual(self.extract(nums=[1,3,3,5,7,9])["status"], "verified")

    def test_needs_input_question_when_nums_missing(self):
        result = self.extract(nums=None)
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("nums", result["missing"])
        self.assertNotIn("C1", self.ctx.learning_candidates)

    def test_variant_detection_conflict_and_left_boundary(self):
        verified = self.extract()
        self.assertEqual(verified["status"], "verified")
        self.assertEqual(verified["candidate_id"], "C1")
        self.assertEqual(verified["field_sources"], {"input": "video", "variant": "video"})
        # 声明闭区间但引文是左闭右开写法 → 冲突，不创建候选
        conflict = self.extract(variant="closed")
        self.assertEqual(conflict["status"], "conflict")
        self.assertEqual(len(self.ctx.learning_candidates), 1)
        # 引文显示找最左位置 → 不支持套用精确查找模板
        other = ToolContext(uuid4(), self.row.id)
        other.videos = lambda: [self.row]
        other.learning = True
        other.record(self.row, "S0002", "SUBTITLE", 0, 4000)
        other.seen["S0002"] = Cue("S0002", 0, 4, "这题用 lower_bound 找最左位置，left = 0, right = len(nums)")
        text = extract_example_tool(other, {
            "algorithm": "binary_search", "variant": "half_open",
            "nums": [1, 2, 2, 3], "target": 2, "source_ids": ["S0002"],
        })
        self.assertEqual(json.loads(text)["status"], "unsupported")
        # 不支持的变体 → 工具错误
        with self.assertRaises(ValueError):
            self.extract(algorithm="bubble_sort", variant="bubble_sort", nums=[1, 2, 3], target=None)

    def test_user_flag_cannot_invent_input(self):
        result = self.extract(user_input=True, source_ids=[])
        self.assertEqual(result["status"], "needs_input")

    def test_user_input_and_concept_only_sources(self):
        self.ctx.question = "用 [3,1,2] 演示全排列"
        user = self.extract(
            algorithm="permutations", variant="used_array", nums=[3, 1, 2],
            target=None, source_ids=[], user_input=True,
        )
        self.assertEqual(user["status"], "verified")
        self.assertEqual(user["field_sources"]["input"], "user")
        candidate = self.ctx.learning_candidates[user["candidate_id"]]
        self.assertEqual(candidate["field_sources"]["input"], "user")
        self.assertEqual(candidate["source_ids"], [])
        # 用户修改既有视频输入 → 标用户来源
        self.ctx.question = "改用 [1,3,5,7,9] 查找 9"
        mixed = self.extract(user_input=True)
        self.assertEqual(mixed["field_sources"]["input"], "mixed")
        self.assertEqual(mixed["status"], "verified")
        # 概念示例：声明不是逐行还原
        concept = self.extract(concept_only=True)
        self.assertTrue(concept["concept_only"])
        self.assertEqual(self.ctx.learning_candidates[concept["candidate_id"]]["field_sources"]["variant"], "template")

    def test_create_visualization_uses_verified_candidate_only(self):
        with self.assertRaises(ValueError):
            self.tools["create_visualization"].invoke({})
        with self.assertRaises(ValueError):
            self.tools["create_visualization"].invoke({"candidate_id": "C99"})
        verified = self.extract()
        result = json.loads(
            self.tools["create_visualization"].invoke({"candidate_id": verified["candidate_id"]})
        )
        self.assertEqual(result["status"], "created")
        self.assertEqual(result["title"], "704 二分查找 · 左闭右开")
        self.assertEqual(result["source_label"], "原片案例 · 模板演示")
        self.assertEqual(result["total_steps"], 4)
        self.assertEqual(result["input"], {"nums": [1, 3, 5, 7, 9], "target": 9})
        self.assertEqual(len(self.ctx.learning_drafts), 1)
        draft = self.ctx.learning_drafts[0]
        self.assertEqual(draft["type"], "visualization")
        self.assertEqual(draft["trace"]["spec"]["variant"], "half_open")
        self.assertEqual(draft["video_id"], str(self.row.id))
        self.assertEqual(draft["example"]["field_sources"]["input"], "video")
        self.assertEqual(draft["source_label"], "原片案例 · 模板演示")
        # 重复创建不新增草稿
        again = json.loads(
            self.tools["create_visualization"].invoke({"candidate_id": verified["candidate_id"]})
        )
        self.assertTrue(again.get("duplicate"))
        self.assertEqual(len(self.ctx.learning_drafts), 1)
        # 自定义输入的中文标签
        self.ctx.learning_drafts = []
        self.ctx.learning_candidates = {}
        self.ctx.question = "用 [1,2,3] 演示全排列"
        perm = self.extract(
            algorithm="permutations", variant="used_array", nums=[1, 2, 3],
            target=None, source_ids=[], user_input=True,
        )
        custom = json.loads(self.tools["create_visualization"].invoke({"candidate_id": perm["candidate_id"]}))
        self.assertEqual(custom["source_label"], "自定义案例 · 模板演示")
        self.assertEqual(custom["result"], {"type": "permutations", "count": 6})
        # 概念示例标签
        self.ctx.learning_drafts = []
        self.ctx.learning_candidates = {}
        concept = self.extract(concept_only=True)
        labelled = json.loads(self.tools["create_visualization"].invoke({"candidate_id": concept["candidate_id"]}))
        self.assertEqual(labelled["source_label"], "等价示例 · 未逐行还原原片")

    def test_learning_registry_excludes_legacy_and_plain_hides_generator(self):
        self.assertEqual(
            set(self.tools),
            {
                "load_video", "search_video", "get_video_content", "get_frames",
                "extract_example", "create_visualization", "get_execution_state",
                "control_visualization", "create_notes",
            },
        )
        plain = ToolContext(uuid4(), self.row.id)
        plain.videos = lambda: [self.row]
        self.assertEqual(
            {tool.name for tool in build_tools(plain)},
            {"load_video", "search_video", "get_video_content", "get_frames", "create_output"},
        )

    def test_candidate_validation_does_not_compute_a_trace(self):
        from videomind.algorithms import run_demo
        with patch("videomind.learning.examples.run_demo", wraps=run_demo) as run:
            candidate = self.extract()
            run.assert_not_called()
            result = self.tools["create_visualization"].invoke({"candidate_id": candidate["candidate_id"]})
            self.assertEqual(json.loads(result)["result"], {"type": "index", "value": 4})
            self.assertNotIn("result_value", json.loads(result))
            run.assert_called_once()

    def test_candidate_ids_stay_inside_turn(self):
        first = self.extract()
        second = self.ctx.learning_candidates[first["candidate_id"]]
        self.assertEqual(second["sources"][0]["id"], "S0001")
        self.assertEqual(second["sources"][0]["start_ms"], 0)
        self.assertEqual(second["sources"][0]["end_ms"], 8000)


def extract_example_tool(ctx, args):
    tools = {tool.name: tool for tool in build_tools(ctx)}
    return tools["extract_example"].invoke(args)


class AgentLearningLoopTests(unittest.TestCase):
    def setUp(self):
        self.row = ready_row()
        self.model = Mock()
        self.ctx = ToolContext(uuid4(), self.row.id, vision=True, model=self.model)
        self.ctx.videos = lambda: [self.row]
        self.ctx.question = "用老师的例子演示一下"
        self.ctx.record(self.row, "S0001", "SUBTITLE", 0, 8000)
        self.ctx.seen["S0001"] = Cue(
            "S0001", 0, 8,
            "数组是 [1, 3, 5, 7, 9]，查找 9。代码：left = 0, right = len(nums) - 1，while left <= right。",
        )
        self.agent = VideoAgent(self.model, self.ctx)

    def call(self, name, args, ident=None):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": ident or uuid4().hex}])

    def test_public_entry_requires_both_artifacts(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [
            self.call("extract_example", {"algorithm":"binary_search","variant":"closed",
                "nums":[1,3,5,7,9],"target":9,"source_ids":["S0001"]}),
            self.call("create_visualization", {"candidate_id":"C1"}),
            AIMessage(content="动画已生成。"),
            self.call("create_notes", {"content":"二分查找笔记"}),
            AIMessage(content="已生成动画与笔记。"),
        ]
        self.agent.ask("请演示二分查找并生成笔记")
        self.assertEqual([d["type"] for d in self.ctx.learning_drafts], ["visualization", "note"])
        self.assertEqual(self.agent.evidence[0]["task_id"], str(self.row.task_id))

    def test_extract_then_create_then_final_text(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [
            self.call("extract_example", {
                "algorithm": "binary_search", "variant": "closed",
                "nums": [1, 3, 5, 7, 9], "target": 9, "source_ids": ["S0001"],
            }),
            self.call("create_visualization", {"candidate_id": "C1"}),
            AIMessage(content="按老师的闭区间写法演示，返回下标 4。"),
        ]
        text = self.agent._learn("用老师的例子演示一下", None)
        self.assertEqual(text, "按老师的闭区间写法演示，返回下标 4。")
        self.assertEqual([item["tool"] for item in self.agent.tool_log], ["extract_example", "create_visualization"])
        self.assertEqual(len(self.ctx.learning_drafts), 1)
        draft = self.ctx.learning_drafts[0]
        self.assertEqual(draft["source_label"], "原片案例 · 模板演示")
        self.assertEqual(draft["trace"]["spec"]["input"], {"nums": [1, 3, 5, 7, 9], "target": 9})

    def test_missing_values_asks_user_without_draft(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [
            self.call("extract_example", {
                "algorithm": "permutations", "variant": "used_array",
                "nums": None, "source_ids": ["S0001"],
            }),
            AIMessage(content="字幕里没有给出数组，画面第三个数看不清，能补充一下数组 nums 吗？"),
        ]
        text = self.agent._learn("用老师的例子演示一下", None)
        self.assertIn("能补充", text)
        self.assertFalse(self.ctx.learning_drafts)
        self.assertEqual(self.agent.tool_log[0]["tool"], "extract_example")
        tool_message = next(m for m in bound.invoke.call_args_list[1].args[0] if m.type == "tool")
        self.assertEqual(json.loads(tool_message.content)["status"], "needs_input")

    def test_conflict_response_keeps_explanation_without_fake_demo(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [
            self.call("extract_example", {
                "algorithm": "binary_search", "variant": "half_open",
                "nums": [1, 3, 5, 7, 9], "target": 9, "source_ids": ["S0001"],
            }),
            AIMessage(content="视频用的是闭区间写法，与左闭右开不同，不能直接套用。"),
        ]
        text = self.agent._learn("用老师的例子演示一下", None)
        self.assertIn("闭区间", text)
        self.assertFalse(self.ctx.learning_drafts)
        tool_message = next(m for m in bound.invoke.call_args_list[1].args[0] if m.type == "tool")
        self.assertEqual(json.loads(tool_message.content)["status"], "conflict")

    def test_early_stop_is_nudged_once_to_generate_demo(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [
            AIMessage(content="我先说明一下思路。"),
            self.call("extract_example", {
                "algorithm": "binary_search", "variant": "closed",
                "nums": [1, 3, 5, 7, 9], "target": 9, "source_ids": ["S0001"],
            }),
            self.call("create_visualization", {"candidate_id": "C1"}),
            AIMessage(content="演示已生成。"),
        ]
        text = self.agent._learn("用老师的例子演示一下", None)
        self.assertEqual(text, "演示已生成。")
        self.assertEqual(bound.invoke.call_count, 4)
        self.assertEqual(len(self.ctx.learning_drafts), 1)

    def test_no_demo_request_text_is_kept_without_extra_model_calls(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [AIMessage(content="这一步把中点右移，因为目标在右半段。")]
        text = self.agent._learn("这一步为什么这样", None)
        self.assertEqual(text, "这一步把中点右移，因为目标在右半段。")
        self.assertEqual(bound.invoke.call_count, 1)
        self.assertFalse(self.ctx.learning_drafts)

    def test_final_fallback_without_text_or_tool(self):
        bound = self.model.bind_tools.return_value
        bound.invoke.side_effect = [AIMessage(content=""), AIMessage(content="")]
        text = self.agent._learn("请演示一下", None)
        self.assertIn("还没有生成演示", text)


if __name__ == "__main__":
    unittest.main()
