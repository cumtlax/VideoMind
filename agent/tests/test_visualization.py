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
        self.tool = self.agent.by_name["create_visualization"]

    def test_invalid_parameters_never_reach_model(self):
        for changes in (
            {"values": []}, {"values": [0]}, {"values": [True]}, {"values": [1] * 11},
            {"target": -1}, {"kind": "binary_search", "values": [3, 1]},
            {"kind": "bubble_sort"}, {"kind": "flow"}, {"kind": "script"},
            {"html": "<script>bad()</script>"}, {"title": " "},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValidationError):
                self.tool.invoke({"spec": {**SPEC, **changes}})
        self.model.invoke.assert_not_called()
        self.assertFalse(self.ctx.visualizations)

    def test_flow_and_array_specs(self):
        flow = {"title": "流程", "kind": "flow", "steps": [
            {"label": "请求", "detail": "发起请求"}, {"label": "响应", "detail": "收到回复"},
        ]}
        for spec in (SPEC, flow, dict(SPEC, kind="binary_search", values=[1, 2]),
                     dict(SPEC, kind="bubble_sort", target=None)):
            self.assertEqual(Visualization.model_validate(spec).kind, spec["kind"])
        self.tool.invoke({"spec": flow})
        self.assertEqual(self.ctx.visualizations[0]["steps"], flow["steps"])

    def test_requires_visible_current_sources_and_supported_review(self):
        self.ctx.record(self.row, "S0001", "SUBTITLE", 0, 4000)
        self.ctx.seen["S0001"] = Cue("S0001", 0, 4, "滑动窗口")
        args = {"spec": SPEC, "source_ids": ["S0001"]}
        self.ctx.visible = set()
        with self.assertRaises(ValueError):
            self.tool.invoke(args)
        self.ctx.visible = {"S0001"}
        with self.assertRaises(ValueError):
            self.tool.invoke(dict(args, video_id="2"))
        self.model.invoke.assert_not_called()
        self.model.invoke.return_value = AIMessage(content='{"supported":false}')
        with self.assertRaises(ValueError):
            self.tool.invoke(args)
        self.assertFalse(self.ctx.visualizations)
        self.assertFalse(self.ctx.output_keys)

    def test_wait_for_video(self):
        self.row = replace(self.row, status="PENDING", coverage=[])
        with self.assertRaises(AwaitVideo):
            self.tool.invoke({"spec": SPEC, "video_id": "1"})
        self.assertFalse(self.ctx.visualizations)

    def test_agent_can_correct_invalid_arguments(self):
        self.model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "create_visualization", "id": str(i),
                                               "args": {"spec": spec}}])
            for i, spec in enumerate((dict(SPEC, values=[0]), SPEC))
        ]
        result = self.agent.ask("演示最短子数组")
        self.assertIn("最短子数组", result)
        self.assertEqual(len(self.ctx.visualizations), 1)
        self.assertEqual(self.model.invoke.call_count, 1)
