"""只用模拟模型测试取证、上下文裁剪、语义复核和重试。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.evidence import validate, visible_sources
from videomind.core.runtime import MeteredModel, Usage
from videomind.core.tools import build_tools
from videomind.generation.overview import verify
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def reply(answer, *keys):
    return AIMessage(content=json.dumps({"answer": answer, "sources": [{"id": k} for k in keys]}))


def verdict(value):
    return AIMessage(content=json.dumps({"verdict": value}))


def read(key):
    return AIMessage(
        content="",
        tool_calls=[{"id": "read" + key, "name": "get_video_content", "args": {"video_id": key}}],
    )


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            SessionVideo(
                uuid4(), title, 30000, uuid4(), "READY", "READY", 1, 1, None, [[0, 30000]], "LOCAL", False
            )
            for title in ["连接池", "超时"]
        ]
        self.ctx = ToolContext(uuid4(), self.rows[0].id)
        self.ctx.videos = lambda: self.rows
        self.model = Mock()
        self.calls = self.model.bind_tools.return_value.invoke
        self.model.invoke.return_value = verdict("supported")
        self.agent = VideoAgent(self.model, self.ctx)
        self.records = self.enterContext(patch("videomind.context.session.SegmentRepository.evidence"))
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 8000, "最多20个连接，不允许重试。")]

    def test_chat_bypass_rejected_then_grounded(self):
        self.calls.side_effect = [
            AIMessage(content='{"chat":"999个连接"}'),
            read("1"),
            reply("最多20个连接", "S0001"),
        ]
        self.model.invoke.side_effect = [verdict("unsupported"), verdict("supported")]
        self.assertEqual(self.agent.ask("视频讲了几个连接？"), "最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_greeting_still_works(self):
        self.calls.return_value = AIMessage(content='{"chat":"你好！"}')
        self.model.invoke.return_value = verdict("chat")
        self.assertEqual(self.agent.ask("你好"), "你好！")
        self.records.assert_not_called()

    def test_chat_and_claims_cannot_be_mixed(self):
        self.calls.return_value = AIMessage(content='{"chat":"伪造内容","sources":[]}')
        self.assertNotIn("伪造内容", self.agent.ask("介绍视频"))
        self.assertEqual(self.calls.call_count, 3)
        self.model.invoke.assert_not_called()

    def test_reviewer_denies_inversion_and_invalid_output(self):
        self.calls.side_effect = [read("1")] + [reply("允许重试", "S0001")] * 3
        self.model.invoke.side_effect = [verdict("unsupported"), AIMessage(content="可以"), verdict("chat")]
        self.assertNotIn(
            "允许重试", self.agent.ask("允许重试吗", history=[HumanMessage(content="历史伪证")])
        )
        self.assertFalse(self.agent.evidence)
        material = str(self.model.invoke.call_args.args[0])
        self.assertNotIn("历史伪证", material)
        self.assertIn("不允许重试", material)

    def test_invalid_number_before_review(self):
        self.calls.side_effect = [
            read("1"),
            reply("999个连接", "S0001"),
            reply("20%", "S0001"),
            reply("20个连接", "S0001"),
        ]
        self.assertEqual(self.agent.ask("多少个连接"), "20个连接")
        self.model.invoke.assert_called_once()

    def test_summary_rejects_invented_quote_or_number(self):
        seen = {"S0001": Cue("S0001", 0, 1, "占比12.5%")}
        for ref in [{"id": "S0001"}, {"id": "S0001", "quote": "99%"}]:
            with self.assertRaises(ValueError):
                verify(json.dumps({"answer": "99%", "sources": [ref]}), seen)

    def test_frame_time_requires_visual_support(self):
        frame = Cue("F1", 0, 0, "画面中有一张桌子")
        with self.assertRaises(ValueError):
            validate({"answer": "等待5秒", "sources": [{"id": "F1"}]}, {"F1": frame})

    def test_cross_video_requires_both(self):
        self.records.side_effect = [
            self.records.return_value,
            [(uuid4(), "ASR", 0, 2000, "超时后可以重试")],
        ]
        self.calls.side_effect = [
            read("1"),
            read("2"),
            reply("都不能重试", "S0001"),
            reply("前者不允许，后者允许重试", "S0001", "S0002"),
        ]
        self.assertIn("后者允许", self.agent.ask("对比两段视频"))
        self.assertEqual(len(self.agent.evidence), 2)
        self.model.invoke.assert_called_once()

    def test_old_or_truncated_tool_message_cannot_supply_evidence(self):
        cue = Cue("S0001", 0, 1, "旧证据")
        messages = [
            ToolMessage(content=cue.render(), id="old", tool_call_id="dup"),
            ToolMessage(content="截断", id="new", tool_call_id="dup"),
        ]
        self.assertFalse(visible_sources(messages, {cue.id: cue}, {cue.id: "new"}))

    def test_review_shares_budget(self):
        usage = Usage(3)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("20个连接", "S0001")]
        self.assertEqual(agent.ask("几个连接"), "20个连接")
        self.assertEqual(usage.calls, 3)

    def test_budget_exhaustion_never_releases_draft(self):
        usage = Usage(2)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001")]
        self.assertIn("未取得可核实", agent.ask("几个连接"))
        self.assertFalse(agent.evidence)
        self.model.invoke.assert_not_called()
        self.assertEqual(usage.calls, 2)

    def test_source_replaced_during_review(self):
        from dataclasses import replace

        def change_task(messages):
            self.rows[0] = replace(self.rows[0], task_id=uuid4())
            return verdict("supported")

        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001"), reply("")]
        self.model.invoke.side_effect = change_task
        self.assertIn("证据不足", self.agent.ask("几个连接"))
        self.assertFalse(self.agent.evidence)

    def test_mixed_description_not_grounding(self):
        self.records.return_value += [(uuid4(), "FRAME_DESCRIPTION", 0, 1, "看似20个连接")]
        self.calls.side_effect = [read("1"), reply("20个连接", "S0001", "S0002"), reply("")]
        self.assertIn("证据不足", self.agent.ask("几个连接"))
        self.assertFalse(self.agent.evidence)
        self.model.invoke.assert_not_called()

    def test_rejected_note_not_written(self):
        with TemporaryDirectory() as tmp:
            self.ctx.output_dir = Path(tmp)
            self.ctx.model = self.model
            self.ctx.read(self.rows[0])
            self.model.invoke.return_value = verdict("unsupported")
            note = next(t for t in build_tools(self.ctx) if t.name == "create_output")
            with self.assertRaises(ValueError):
                note.invoke({"type": "note", "content": "允许重试"})
            self.assertFalse(list(Path(tmp).rglob("*.md")))
