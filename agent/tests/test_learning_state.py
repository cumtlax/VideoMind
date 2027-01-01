"""S6 学习交互：执行状态读取、定位指令、笔记与产物组合。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.tools import build_tools
from videomind.learning.state import (
    control_command,
    create_note_draft,
    execution_state,
    read_state,
)
from videomind.runtime.model import Usage
from videomind.service import generate_answer
from videomind.storage.models import SessionVideo

FIXTURES = Path(__file__).parent / "fixtures" / "visualization"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def visual_draft(trace, ident="11111111-1111-1111-1111-111111111111"):
    return {
        "type": "visualization",
        "slot": "demo",
        "id": ident,
        "title": "46 全排列 · used 数组",
        "source_label": "原片案例 · 模板演示",
        "trace": trace,
        "video_id": None,
        "task_id": None,
    }


def context_with_trace(trace, question="为什么这里还没变成 false", step=None):
    row = SessionVideo(uuid4(), "全排列", 60000, uuid4(), "READY", "READY", 1, 1, None,
                       [[0, 60000]], "LOCAL", True)
    ctx = ToolContext(uuid4(), row.id, model=Mock())
    ctx.videos = lambda: [row]
    ctx.question = question
    ctx.learning = True
    ctx.learning_drafts = [visual_draft(trace)]
    if step is not None:
        ctx.visualization_context = {
            "visualization_id": "11111111-1111-1111-1111-111111111111",
            "revision": 1,
            "step": step,
        }
    return ctx


class ExecutionStateTests(unittest.TestCase):
    def setUp(self):
        self.trace = load("permutations.json")
        self.frames = self.trace["frames"]
        self.pop = next(i for i, f in enumerate(self.frames) if f["event"] == "pop_path")

    def test_state_on_pop_path_shows_transition_and_code_line(self):
        state = execution_state(self.trace, self.pop)
        self.assertEqual(state["step"], self.pop)
        self.assertEqual(state["total_steps"], self.trace["total_steps"])
        self.assertFalse(state["is_initial"])
        self.assertEqual(state["event"], "pop_path")
        self.assertEqual(state["line_id"], "pop_path")
        self.assertEqual(state["line_number"], self.trace["code"]["lines"]["pop_path"])
        self.assertIn("path.pop()", state["code_line"])
        self.assertEqual(state["variables"]["path"], [1, 2])
        self.assertEqual(state["variables"]["used"], [True, True, True])
        self.assertEqual(state["previous"]["step"], self.pop - 1)
        self.assertEqual(state["previous"]["event"], "return")
        self.assertEqual(state["previous"]["variables"]["path"], [1, 2, 3])
        self.assertEqual(
            state["changes"], [{"name": "path", "before": "[1, 2, 3]", "after": "[1, 2]"}]
        )
        self.assertEqual(len(state["stack"]), 3)
        self.assertEqual(state["active_node"], "0/0/1")
        self.assertEqual(state["description"], self.frames[self.pop]["description"])
        # 下一步才释放标记
        release = execution_state(self.trace, self.pop + 1)
        self.assertEqual(release["event"], "release_used")
        self.assertEqual(release["changes"], [{"name": "used", "before": "[true, true, true]", "after": "[true, true, false]"}])

    def test_initial_and_bounds(self):
        initial = execution_state(self.trace, 0)
        self.assertTrue(initial["is_initial"])
        self.assertIsNone(initial["previous"])
        self.assertEqual(initial["changes"], [])
        self.assertEqual(initial["event"], "init")
        with self.assertRaises(ValueError):
            execution_state(self.trace, -1)
        with self.assertRaises(ValueError):
            execution_state(self.trace, self.trace["total_steps"] + 1)
        with self.assertRaises(ValueError):
            execution_state(self.trace, 1.5)

    def test_read_state_defaults_to_frozen_context_step(self):
        ctx = context_with_trace(self.trace, step=self.pop)
        payload = json.loads(read_state(ctx))
        self.assertEqual(payload["step"], self.pop)
        self.assertEqual(payload["visualization_id"], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(payload["revision"], 1)
        explicit = json.loads(read_state(ctx, 0))
        self.assertEqual(explicit["step"], 0)
        self.assertTrue(explicit["is_initial"])

    def test_explicit_id_and_note_keep_frozen_revision(self):
        ctx = context_with_trace(self.trace, step=self.pop)
        ctx.learning_drafts.clear()
        ref = ctx.visualization_context
        detail = dict(self.trace, conversation_id=str(ctx.conversation_id), revision=1)
        with patch("videomind.storage.learning.visualization_detail", return_value=detail) as lookup:
            state = json.loads(read_state(ctx, visualization_id=ref["visualization_id"]))
            lookup.assert_called_with(ref["visualization_id"], 1)
            self.assertEqual(state["step"], self.pop)
            create_note_draft(ctx, content="回溯笔记")
        link = ctx.learning_drafts[-1]["references"][0]
        self.assertEqual(link["visualization_id"], ref["visualization_id"])
        self.assertEqual(link["revision"], 1)

    def test_binary_state_compares_operands(self):
        closed = load("binary_closed.json")
        compare = next(i for i, f in enumerate(closed["frames"]) if f["event"] == "compare")
        state = execution_state(closed, compare)
        self.assertEqual(state["line_id"], "cmp_lt")
        self.assertEqual(state["operands"]["excluded"], [0, 3])
        self.assertEqual(state["variables"]["mid"], 3)


class ControlCommandTests(unittest.TestCase):
    def setUp(self):
        self.trace = load("permutations.json")
        self.frames = self.trace["frames"]
        self.pops = [i for i, f in enumerate(self.frames) if f["event"] == "pop_path"]

    def test_first_and_second_occurrence(self):
        ctx = context_with_trace(self.trace, "回到第一次撤销选择")
        result = json.loads(control_command(ctx, "pop_path", 1))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["step"], self.pops[0])
        self.assertEqual(result["visualization_id"], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(result["revision"], 1)
        self.assertEqual(len(ctx.visualization_commands), 1)
        command = ctx.visualization_commands[0]
        self.assertEqual(command["type"], "locate")
        self.assertEqual(command["step"], self.pops[0])
        self.assertEqual(command["occurrence"], 1)
        self.assertEqual(len(command["command_id"]), 36)
        second = json.loads(control_command(ctx, "pop_path", 2))
        self.assertEqual(second["step"], self.pops[1])
        self.assertNotEqual(second["command_id"], result["command_id"])
        self.assertEqual(len(ctx.visualization_commands), 2)

    def test_missing_event_does_not_create_command(self):
        ctx = context_with_trace(self.trace, "跳到第 999 次撤销")
        missing = json.loads(control_command(ctx, "pop_path", 999))
        self.assertEqual(missing["status"], "not_found")
        self.assertIn("没有第 999 次", missing["message"])
        unknown = json.loads(control_command(ctx, "unknown_event", 1))
        self.assertEqual(unknown["status"], "not_found")
        self.assertIn("可定位事件", unknown["message"])
        self.assertEqual(ctx.visualization_commands, [])
        with self.assertRaises(ValueError):
            control_command(ctx, "pop_path", 0)

    def test_ignores_non_control_questions(self):
        ctx = context_with_trace(self.trace, "为什么这里还是 true")
        ignored = json.loads(control_command(ctx, "pop_path", 1))
        self.assertEqual(ignored["status"], "ignored")
        self.assertEqual(ctx.visualization_commands, [])

    def test_visualization_id_override_and_foreign_owner(self):
        ctx = context_with_trace(self.trace, "定位到第一次比较")
        # 没有数据库记录时显式指定未知 id 会报错
        with self.assertRaises(ValueError):
            control_command(ctx, "compare", 1, visualization_id=str(uuid4()))


class NoteDraftTests(unittest.TestCase):
    def test_note_requires_content_and_links_visualization(self):
        trace = load("permutations.json")
        ctx = context_with_trace(trace)
        with self.assertRaises(ValueError):
            create_note_draft(ctx, title="笔记", content="  ")
        result = create_note_draft(ctx, title="全排列笔记", content="# 思路\n回溯。")
        self.assertEqual(result["status"], "created")
        self.assertEqual(result["references"], 2)
        draft = ctx.learning_drafts[-1]
        self.assertEqual(draft["type"], "note")
        self.assertEqual(draft["title"], "全排列笔记")
        self.assertEqual(draft["references"][0]["type"], "visualization")
        self.assertEqual(draft["references"][0]["visualization_id"], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(draft["references"][1]["type"], "video")
        self.assertEqual(draft["references"][1]["video_id"], str(ctx.current_video_id))
        self.assertEqual(draft["source_label"], "原片案例 · 模板演示")
        again = create_note_draft(ctx, title="另一份", content="内容")
        self.assertTrue(again["duplicate"])
        self.assertEqual(len([d for d in ctx.learning_drafts if d["type"] == "note"]), 1)
        with self.assertRaises(ValueError):
            create_note_draft(ctx, title="太长", content="x" * 20001)

    def test_note_includes_video_reference_from_candidate(self):
        trace = load("permutations.json")
        ctx = context_with_trace(trace)
        ctx.learning_candidates["C1"] = {
            "id": "C1", "video_id": "video-1",
            "sources": [{"id": "S0001", "type": "SUBTITLE", "start_ms": 1000, "end_ms": 4000}],
        }
        create_note_draft(ctx, title="笔记", content="正文")
        refs = ctx.learning_drafts[-1]["references"]
        kinds = {item["type"] for item in refs}
        self.assertEqual(kinds, {"visualization", "video"})
        video = next(item for item in refs if item["type"] == "video")
        self.assertEqual(video["video_id"], "video-1")
        self.assertEqual(video["start_ms"], 1000)


class LearningInteractionFlowTests(unittest.TestCase):
    def setUp(self):
        self.trace = load("permutations.json")
        self.pop = next(i for i, f in enumerate(self.trace["frames"]) if f["event"] == "pop_path")

    def call(self, name, args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])

    def test_learning_registry_has_nine_tools_and_hides_create_output(self):
        ctx = context_with_trace(self.trace)
        names = {tool.name for tool in build_tools(ctx)}
        self.assertEqual(
            names,
            {
                "load_video", "search_video", "get_video_content", "get_frames",
                "extract_example", "create_visualization", "get_execution_state",
                "control_visualization", "create_notes",
            },
        )
        self.assertNotIn("create_output", names)

    def test_ask_supplies_frozen_frame_even_when_model_answers_immediately(self):
        ctx = context_with_trace(self.trace, step=self.pop)
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(content="尚未释放。")
        detail = dict(self.trace, conversation_id=str(ctx.conversation_id), revision=1)
        with patch("videomind.storage.learning.visualization_detail", return_value=detail):
            result = VideoAgent(model, ctx).ask("为什么这里还是 true？")
        self.assertIn("尚未释放", result)
        messages = model.bind_tools.return_value.invoke.call_args.args[0]
        self.assertTrue(any("pop_path" in m.content and "release_used" not in m.content for m in messages))

    def test_state_question_uses_frozen_step_without_video_tools(self):
        ctx = context_with_trace(self.trace, question="为什么这里还没变成 false", step=self.pop)
        ctx.model.question = ctx.question
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("get_execution_state", {"step": self.pop}),
            AIMessage(content="path 已缩短为 [1, 2]，但 used[2] 仍是 true，下一行才释放标记。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn(ctx.question, None)
        self.assertIn("下一行才释放", text)
        self.assertEqual([item["tool"] for item in agent.tool_log], ["get_execution_state"])
        tool_message = next(
            m for m in model.bind_tools.return_value.invoke.call_args_list[1].args[0]
            if m.type == "tool"
        )
        payload = json.loads(tool_message.content)
        self.assertEqual(payload["event"], "pop_path")
        self.assertEqual(payload["variables"]["path"], [1, 2])
        self.assertEqual(payload["previous"]["variables"]["path"], [1, 2, 3])
        self.assertEqual(ctx.visualization_commands, [])

    def test_control_command_reaches_generate_answer_artifacts(self):
        ctx = context_with_trace(self.trace, question="回到第一次撤销选择")
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("control_visualization", {"event": "pop_path", "occurrence": 1}),
            AIMessage(content="已定位到第一次撤销选择。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn(ctx.question, None)
        self.assertEqual(text, "已定位到第一次撤销选择。")
        self.assertEqual(len(ctx.visualization_commands), 1)
        class FakeAgent:
            context = ctx
            model = Mock(usage=Usage())
            evidence = []
            correction = None
            tool_log = []

            def ask(self, question, memory=None):
                return "已定位到第一次撤销选择。"

        answer, evidence, artifacts, drafts = generate_answer(FakeAgent(), ctx.question, None)
        self.assertEqual(answer, text)
        command_artifacts = [item for item in artifacts if isinstance(item, dict) and "visualization_command" in item]
        self.assertEqual(len(command_artifacts), 1)
        self.assertEqual(command_artifacts[0]["visualization_command"]["step"], self.pop)

    def test_demo_and_note_are_reported_separately(self):
        ctx = context_with_trace(self.trace)
        ctx.learning = True
        ctx.seen.clear()
        # 已有一份演示草稿，再要求笔记
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("create_notes", {
                "title": "46 全排列笔记",
                "content": "# 思路\n回溯 + used。\n## 易错点\n弹出后下一行才释放标记。",
            }),
            AIMessage(content="已整理笔记，并保留原演示。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn("同时给我笔记", None)
        self.assertIn("笔记", text)
        kinds = [item["type"] for item in ctx.learning_drafts]
        self.assertIn("visualization", kinds)
        self.assertIn("note", kinds)
        self.assertEqual(len(ctx.visualization_commands), 0)

    def test_failed_tool_keeps_other_artifact(self):
        ctx = context_with_trace(self.trace)
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            # 空正文的笔记工具调用会失败；模型随后给出说明
            self.call("create_notes", {"title": "空笔记", "content": "  "}),
            AIMessage(content="笔记未生成（正文为空），原有演示仍可查看。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn("整理笔记", None)
        self.assertIn("原有演示仍可查看", text)
        self.assertEqual([d["type"] for d in ctx.learning_drafts], ["visualization"])


if __name__ == "__main__":
    unittest.main()
