"""学习交互：执行状态读取、定位指令、笔记与产物组合。"""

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
from videomind.learning.state import control_command, create_note_draft, execution_state, read_state
from videomind.runtime.model import Usage
from videomind.service import generate_answer
from videomind.storage.models import SessionVideo

FIXTURES = Path(__file__).parent / "fixtures" / "visualization"


def load(name="cycle.json"):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def visual_draft(trace, ident="11111111-1111-1111-1111-111111111111"):
    return {
        "type": "visualization",
        "slot": "demo",
        "id": ident,
        "title": "环形链表 II · 快慢指针",
        "source_label": "原片案例 · AI 动画",
        "trace": trace,
        "video_id": None,
        "task_id": None,
    }


def context_with_trace(trace, question="为什么这里还没清空", step=None):
    row = SessionVideo(uuid4(), "环形链表", 60000, uuid4(), "READY", "READY", None, "LOCAL", True)
    ctx = ToolContext(uuid4(), row.id, model=Mock())
    ctx.videos = lambda: [row]
    ctx.question = question
    ctx.learning = True
    ctx.learning_drafts = [visual_draft(trace)]
    if step is not None:
        ctx.visualization_context = {
            "visualization_id": "11111111-1111-1111-1111-111111111111",
            "step": step,
        }
    return ctx


class ExecutionStateTests(unittest.TestCase):
    def setUp(self):
        self.trace = load()
        self.frames = self.trace["frames"]
        self.advance = next(i for i, f in enumerate(self.frames) if f["event"] == "advance")

    def test_state_on_frame_shows_transition_and_code_line(self):
        state = execution_state(self.trace, 1)
        self.assertEqual(state["step"], 1)
        self.assertEqual(state["total_steps"], self.trace["total_steps"])
        self.assertFalse(state["is_initial"])
        self.assertEqual(state["event"], "advance")
        self.assertEqual(state["line_number"], 4)
        self.assertEqual(state["code_line"], "slow = slow.next")
        self.assertEqual(state["variables"], {"slow": 1, "fast": 2})
        self.assertEqual(state["previous"]["step"], 0)
        self.assertEqual(state["previous"]["variables"], {"slow": 0, "fast": 0})
        self.assertEqual(
            state["changes"],
            [{"name": "slow", "before": "0", "after": "1"},
             {"name": "fast", "before": "0", "after": "2"}],
        )
        for legacy in ("stack", "active_node", "result_count", "operands"):
            self.assertNotIn(legacy, state)
        reset = execution_state(self.trace, 4)
        self.assertEqual(reset["event"], "reset")
        self.assertEqual(reset["changes"], [{"name": "slow", "before": "3", "after": "0"}])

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
        ctx = context_with_trace(self.trace, step=1)
        payload = json.loads(read_state(ctx))
        self.assertEqual(payload["step"], 1)
        self.assertEqual(payload["visualization_id"], "11111111-1111-1111-1111-111111111111")
        explicit = json.loads(read_state(ctx, 0))
        self.assertEqual(explicit["step"], 0)
        self.assertTrue(explicit["is_initial"])

    def test_explicit_id_and_note_keep_frozen_input(self):
        ctx = context_with_trace(self.trace, step=1)
        ctx.learning_drafts.clear()
        ref = ctx.visualization_context
        ref["example"] = "[2,3]"
        detail = dict(self.trace, conversation_id=str(ctx.conversation_id))
        with patch("videomind.storage.learning.visualization_detail", return_value=detail) as lookup:
            state = json.loads(read_state(ctx, visualization_id=ref["visualization_id"]))
            lookup.assert_called_with(ref["visualization_id"], conversation_id=ctx.conversation_id, example="[2,3]")
            self.assertEqual(state["step"], 1)
            create_note_draft(ctx, content="快慢指针笔记")
        link = ctx.learning_drafts[-1]["references"][0]
        self.assertEqual(link["visualization_id"], ref["visualization_id"])
        self.assertEqual(link["example"], "[2,3]")


class ControlCommandTests(unittest.TestCase):
    def setUp(self):
        self.trace = load()
        self.advances = [i for i, f in enumerate(self.trace["frames"]) if f["event"] == "advance"]

    def test_locate_by_frozen_timeline_index(self):
        ctx = context_with_trace(self.trace, "第一次移动在哪？帮我切过去")
        ctx.allow_locate = True
        timeline = json.loads(read_state(ctx))["timeline"]
        targets = [i for i, event, _ in timeline if event == "advance"]
        self.assertEqual(targets, self.advances)
        commands = [json.loads(control_command(ctx, step)) for step in targets[:2]]
        self.assertEqual([c["step"] for c in commands], self.advances[:2])
        self.assertNotEqual(commands[0]["command_id"], commands[1]["command_id"])

    def test_invalid_step_does_not_create_command(self):
        ctx = context_with_trace(self.trace, "跳到第999步")
        ctx.allow_locate = True
        for step in (999, -1, True):
            with self.assertRaises(ValueError):
                control_command(ctx, step)
        self.assertFalse(ctx.visualization_commands)

    def test_ignores_non_control_questions(self):
        ctx = context_with_trace(self.trace, "为什么这里还是 0")
        ignored = json.loads(control_command(ctx, 1))
        self.assertEqual(ignored["status"], "ignored")
        self.assertEqual(ctx.visualization_commands, [])

    def test_visualization_id_override_and_foreign_owner(self):
        ctx = context_with_trace(self.trace, "定位到第一次移动")
        ctx.allow_locate = True
        with self.assertRaises(ValueError):
            control_command(ctx, 1, visualization_id=str(uuid4()))


class NoteDraftTests(unittest.TestCase):
    def test_note_requires_content_and_links_visualization(self):
        trace = load()
        ctx = context_with_trace(trace)
        with self.assertRaises(ValueError):
            create_note_draft(ctx, title="笔记", content="  ")
        result = create_note_draft(ctx, title="快慢指针笔记", content="# 思路\n双指针。")
        self.assertEqual(result["status"], "created")
        self.assertEqual(result["references"], 2)
        draft = ctx.learning_drafts[-1]
        self.assertEqual(draft["type"], "note")
        self.assertEqual(draft["title"], "快慢指针笔记")
        self.assertEqual(draft["references"][0]["type"], "visualization")
        self.assertEqual(draft["references"][0]["visualization_id"], "11111111-1111-1111-1111-111111111111")
        self.assertEqual(draft["references"][1]["type"], "video")
        self.assertEqual(draft["references"][1]["video_id"], str(ctx.current_video_id))
        self.assertEqual(draft["source_label"], "原片案例 · AI 动画")
        again = create_note_draft(ctx, title="另一份", content="内容")
        self.assertTrue(again["duplicate"])
        self.assertEqual(len([d for d in ctx.learning_drafts if d["type"] == "note"]), 1)
        with self.assertRaises(ValueError):
            create_note_draft(ctx, title="太长", content="x" * 20001)

    def test_note_includes_video_reference_from_animation(self):
        ctx = context_with_trace(load())
        ctx.learning_drafts = [dict(visual_draft(load()), source_refs=[
            {"video_id": "video-1", "start_ms": 1000, "end_ms": 4000}
        ])]
        create_note_draft(ctx, title="笔记", content="正文")
        refs = ctx.learning_drafts[-1]["references"]
        kinds = {item["type"] for item in refs}
        self.assertEqual(kinds, {"visualization", "video"})
        video = next(item for item in refs if item["type"] == "video")
        self.assertEqual(video["video_id"], "video-1")
        self.assertEqual(video["start_ms"], 1000)

    def test_note_body_drops_parenthesized_source_ids(self):
        ctx = context_with_trace(load())
        create_note_draft(ctx, title="笔记", content="暴力枚举（S0009–S0010）。\n复杂度（S0011、S0012），见 [S0013]。")
        self.assertEqual(ctx.learning_drafts[-1]["content"], "暴力枚举。\n复杂度，见 。")
        other = context_with_trace(load())
        with self.assertRaises(ValueError):
            create_note_draft(other, title="空", content="（S0009）")


class LearningInteractionFlowTests(unittest.TestCase):
    def setUp(self):
        self.trace = load()
        self.step = 1

    def call(self, name, args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])

    def test_learning_registry_has_eight_tools_and_hides_create_output(self):
        ctx = context_with_trace(self.trace)
        names = {tool.name for tool in build_tools(ctx)}
        self.assertEqual(
            names,
            {
                "load_video", "search_video", "get_video_content", "get_frames",
                "create_visualization", "get_execution_state",
                "control_visualization", "create_notes",
            },
        )
        self.assertNotIn("create_output", names)

    def test_mention_of_animation_in_step_question_does_not_request_a_new_one(self):
        ctx = context_with_trace(self.trace, step=self.step)
        model = Mock()
        invoke = model.bind_tools.return_value.invoke
        invoke.return_value = AIMessage(content="slow 向前走了一步。")
        detail = dict(self.trace, conversation_id=str(ctx.conversation_id))
        with patch("videomind.storage.learning.visualization_detail", return_value=detail):
            answer = VideoAgent(model, ctx).ask("这个动画里 slow 为什么在这里？")
        self.assertEqual(answer, "slow 向前走了一步。")
        self.assertEqual(invoke.call_count, 1)
        self.assertFalse(ctx.learning_drafts)

    def test_ask_supplies_frozen_frame_even_when_model_answers_immediately(self):
        ctx = context_with_trace(self.trace, step=self.step)
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = AIMessage(content="还没有相遇。")
        detail = dict(self.trace, conversation_id=str(ctx.conversation_id))
        with patch("videomind.storage.learning.visualization_detail", return_value=detail):
            result = VideoAgent(model, ctx).ask("为什么这里还是 0？")
        self.assertIn("还没有相遇", result)
        messages = model.bind_tools.return_value.invoke.call_args.args[0]
        self.assertTrue(any('"event": "advance"' in m.content or '"event":"advance"' in m.content for m in messages))

    def test_state_question_uses_frozen_step_without_video_tools(self):
        ctx = context_with_trace(self.trace, question="为什么这里 slow 是 1", step=self.step)
        ctx.model.question = ctx.question
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("get_execution_state", {"step": self.step}),
            AIMessage(content="slow 从 0 前进到 1，fast 到 2。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn(ctx.question, None)
        self.assertIn("前进到 1", text)
        self.assertEqual([item["tool"] for item in agent.tool_log], ["get_execution_state"])
        tool_message = next(
            m for m in model.bind_tools.return_value.invoke.call_args_list[1].args[0]
            if m.type == "tool"
        )
        payload = json.loads(tool_message.content)
        self.assertEqual(payload["event"], "advance")
        self.assertEqual(payload["variables"], {"slow": 1, "fast": 2})
        self.assertEqual(payload["previous"]["variables"], {"slow": 0, "fast": 0})
        self.assertEqual(ctx.visualization_commands, [])

    def test_control_command_reaches_generate_answer_artifacts(self):
        ctx = context_with_trace(self.trace, question="回到第一次移动指针")
        ctx.allow_locate = True
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("control_visualization", {"step":self.step}),
            AIMessage(content="已定位到第一次移动。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn(ctx.question, None)
        self.assertEqual(text, "已定位到第一次移动。")
        self.assertEqual(len(ctx.visualization_commands), 1)

        class FakeAgent:
            context = ctx
            model = Mock(usage=Usage())
            evidence = []
            correction = None
            tool_log = []

            def ask(self, question, memory=None):
                return "已定位到第一次移动。"

        answer, evidence, artifacts, drafts = generate_answer(FakeAgent(), ctx.question, None)
        self.assertEqual(answer, text)
        command_artifacts = [item for item in artifacts if isinstance(item, dict) and "visualization_command" in item]
        self.assertEqual(len(command_artifacts), 1)
        self.assertEqual(command_artifacts[0]["visualization_command"]["step"], self.step)

    def test_demo_and_note_are_reported_separately(self):
        ctx = context_with_trace(self.trace)
        ctx.learning = True
        ctx.seen.clear()
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            self.call("create_notes", {
                "title": "环形链表笔记",
                "content": "# 思路\n快慢指针。\n## 易错点\n重置后两指针同步走。",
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
            self.call("create_notes", {"title": "空笔记", "content": "  "}),
            AIMessage(content="笔记未生成（正文为空），原有演示仍可查看。"),
        ]
        agent = VideoAgent(model, ctx)
        text = agent._learn("整理笔记", None)
        self.assertIn("原有演示仍可查看", text)
        self.assertEqual([d["type"] for d in ctx.learning_drafts], ["visualization"])


if __name__ == "__main__":
    unittest.main()
