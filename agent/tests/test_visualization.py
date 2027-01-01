import unittest
from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

from langchain_core.messages import AIMessage
from pydantic import ValidationError
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.generation.visualization import Visualization
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue
from videomind.workflow.coverage import AwaitVideo

SPEC = {"kind": "sliding_window", "title": "最短子数组", "values": [2, 3, 1, 2, 4, 3], "target": 7}


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.row = SessionVideo(uuid4(), "滑动窗口", 9000, uuid4(), "READY", "READY", 1, 1, None,
                                [[0, 9000]], "LOCAL", True)
        self.model = Mock()
        self.model.invoke.return_value = AIMessage(content='{"supported":true}')
        self.ctx = ToolContext(uuid4(), self.row.id, model=self.model)
        self.ctx.videos = lambda: [self.row]
        self.agent = VideoAgent(self.model, self.ctx)
        self.ctx.learning = True
        self.tool = VideoAgent(self.model, self.ctx).by_name["extract_example"]

    def test_invalid_parameters_never_reach_model(self):
        for changes in (
            {"values": []}, {"values": [0]}, {"values": [True]}, {"values": [1] * 11},
            {"target": -1}, {"kind": "binary_search", "values": [3, 1]},
            {"kind": "bubble_sort"}, {"kind": "flow"}, {"kind": "script"},
            {"html": "<script>bad()</script>"}, {"title": " "},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                Visualization.model_validate({**SPEC, **changes})
        self.model.invoke.assert_not_called()
        self.assertFalse(self.ctx.learning_drafts)

    def test_flow_and_array_specs(self):
        flow = {"title": "流程", "kind": "flow", "steps": [
            {"label": "请求", "detail": "发起请求"}, {"label": "响应", "detail": "收到回复"},
        ]}
        for spec in (SPEC, flow, dict(SPEC, kind="binary_search", values=[1, 2]),
                     dict(SPEC, kind="bubble_sort", target=None)):
            self.assertEqual(Visualization.model_validate(spec).kind, spec["kind"])
        self.assertNotIn("create_visualization", self.agent.by_name)

    def test_requires_visible_current_sources_and_supported_variant(self):
        self.ctx.record(self.row, "S0001", "SUBTITLE", 0, 4000)
        self.ctx.seen["S0001"] = Cue("S0001", 0, 4, "交换法全排列 [1,2]")
        args = dict(algorithm="permutations", variant="used_array", nums=[1,2], source_ids=["S0001"])
        self.ctx.visible = set()
        with self.assertRaises(ValueError):
            self.tool.invoke(args)
        self.ctx.visible = {"S0001"}
        self.assertIn("unsupported", self.tool.invoke(args))
        self.assertFalse(self.ctx.learning_candidates)
        self.assertFalse(self.ctx.output_keys)

    def test_wait_for_video(self):
        self.row = replace(self.row, status="PENDING", coverage=[])
        with self.assertRaises(AwaitVideo):
            self.agent.by_name["get_video_content"].invoke({})
        self.assertFalse(self.ctx.learning_drafts)

    def test_agent_can_correct_invalid_arguments(self):
        self.model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"name":"create_visualization","args":{"candidate_id":"C99"},"id":"a"}]),
            AIMessage(content="", tool_calls=[{"name":"extract_example","id":"b","args":{
                "algorithm":"permutations","variant":"used_array","nums":[1,2],"user_input":True}}]),
            AIMessage(content="", tool_calls=[{"name":"create_visualization","args":{"candidate_id":"C1"},"id":"c"}]),
            AIMessage(content="全排列已生成。"),
        ]
        self.assertIn("全排列", self.agent.ask("演示 [1,2] 的全排列"))
        self.assertEqual(len(self.ctx.learning_drafts), 1)
        self.assertEqual(self.model.bind_tools.return_value.invoke.call_count, 4)
