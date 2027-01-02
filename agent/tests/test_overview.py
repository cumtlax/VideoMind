"""单次摘要、缓存与证据复核。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.generation.overview import (
    present,
    reviewed_summary,
    SummaryValidationError,
)
from videomind.runtime.model import MeteredModel, Usage
from videomind.storage import cache
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def draft(*ids, text="缓存。"):
    return AIMessage(content=json.dumps({"answer": text, "sources": [{"id": i} for i in ids]}))


def verdict(ok):
    return AIMessage(content=json.dumps({"verdict": "supported" if ok else "unsupported"}))


class OverviewTests(unittest.TestCase):
    def test_direct_source_beats_preamble_and_coarse_source_shows_interval(self):
        cues = {
            "S1": Cue("S1", 30, 31, "接下来。"),
            "S2": Cue("S2", 42.2, 45, "添加索引。"),
            "S3": Cue("S3", 90.16, 120, "测试响应时间。"),
        }
        result = present({"claims": [
            {"answer": "添加索引。", "sources": [{"id": "S1"}, {"id": "S2"}]},
            {"answer": "测试响应时间。", "sources": [{"id": "S3"}]},
        ]}, cues)
        self.assertIn("00:00:42 · 00:01:30–00:02:00", result.brief)
        self.assertNotIn("00:00:30", result.markdown)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "cache"
        self.enterContext(patch.object(cache, "ROOT", self.root))
        self.video = uuid4()
        self.rows = [Cue(f"S{n:04}", n, n + 1, "缓存" * 400) for n in range(1, 17)]

    def test_rejected_timeline_is_not_published(self):
        model = Mock()
        model.invoke.side_effect = [draft("S0001"), verdict(False)] * 2
        with self.assertRaises(SummaryValidationError):
            reviewed_summary(model, self.rows, "按步骤演示", timeline=True, video_id=self.video)
        self.assertEqual(model.invoke.call_count, 4)
        self.assertFalse(list(self.root.rglob("summary-*.json")))

    def test_timeline_orders_verified_steps(self):
        model = Mock()
        model.invoke.side_effect = [AIMessage(content=json.dumps({"claims": [
            {"answer": "结束", "sources": [{"id": "S0002"}]},
            {"answer": "开始", "sources": [{"id": "S0001"}]},
        ]})), verdict(True)]
        result = reviewed_summary(model, self.rows, "步骤", timeline=True)
        self.assertLess(result.markdown.index("开始"), result.markdown.index("结束"))

    def test_summary_uses_one_complete_input_and_a_scoped_cache(self):
        def run(fake, scope="a"):
            return reviewed_summary(MeteredModel(fake, Usage()), self.rows, "总结", video_id=self.video, scope=scope)

        fake = Mock()
        fake.invoke.side_effect = [draft("S0001", "S0016"), verdict(True)]
        self.assertIn("缓存", run(fake).brief)
        prompt = fake.invoke.call_args_list[0].args[0][1].content
        self.assertTrue(all(cue.id in prompt for cue in self.rows))
        self.assertEqual(fake.invoke.call_count, 2)
        fake.reset_mock()
        fake.invoke.side_effect = [verdict(True)]
        run(fake)
        fake.invoke.assert_called_once()
        fake.invoke.side_effect = OSError("cache miss")
        with self.assertRaises(OSError):
            run(fake, "another session")

    def test_review_repairs_only_near_citations(self):
        model = Mock()
        model.invoke.side_effect = [draft("S0001"), verdict(False), draft("S0001", "S0002"), verdict(True)]
        result = reviewed_summary(model, self.rows, "总结")
        self.assertEqual(len(result.claims[0]["sources"]), 2)
        repair = model.invoke.call_args_list[2].args[0][-1].content
        self.assertIn("[S0002]", repair)
        self.assertNotIn("[S0016]", repair)
        self.assertEqual(model.invoke.call_count, 4)

    def test_short_cue_repair_recovers_nearby_context_but_stops_at_pause(self):
        rows = [Cue(f"S{i:04}", t, t + 1, "缓存") for i, t in enumerate([0, 2, 4, 6, 16], 1)]
        model = Mock()
        model.invoke.side_effect = [draft("S0001"), verdict(False), draft("S0001", "S0004"), verdict(True)]
        reviewed_summary(model, rows, "总结")
        repair = model.invoke.call_args_list[2].args[0][-1].content
        self.assertIn("[S0004]", repair)
        self.assertNotIn("[S0005]", repair)

    def test_corrected_draft_replaces_rejected_one_but_is_still_reviewed(self):
        model = Mock()
        model.invoke.side_effect = [
            draft("S0001", text="初稿"),
            verdict(False),
            draft("S0002", text="修订"),
            verdict(True),
        ]
        reviewed_summary(model, self.rows, "总结", video_id=self.video)
        model.reset_mock()
        model.invoke.side_effect = [verdict(True)]
        output = reviewed_summary(model, self.rows, "总结", video_id=self.video)
        self.assertIn("修订", output.brief)
        self.assertIn("修订", model.invoke.call_args.args[0][1].content)
        model.invoke.assert_called_once()

    def test_request_budget_reserves_review(self):
        fake = Mock()
        with self.assertRaisesRegex(ValueError, "预算不足"):
            reviewed_summary(MeteredModel(fake, Usage(1)), self.rows, "总结")
        fake.invoke.assert_not_called()

    def test_repair_cannot_invent_sources(self):
        model = Mock()
        model.invoke.side_effect = [draft("S0001"), verdict(False), draft("S0016")]
        with self.assertRaisesRegex(ValueError, "未知证据"):
            reviewed_summary(model, self.rows, "总结")

    def test_summary_review_retry_uses_only_small_window(self):
        model = Mock()
        model.invoke.side_effect = [draft("S0001", text="有5个"), verdict(False), draft("S0001"), verdict(True)]
        reviewed_summary(model, self.rows, "总结")
        self.assertNotIn("S0016", model.invoke.call_args_list[2].args[0][-1].content)

    def test_explicit_verified_subset_preserves_coverage_and_references(self):
        rows = [Cue(f"S{i:04}", t, t + 1, "缓存") for i, t in enumerate([0, 1, 5, 10], 1)]
        raw = AIMessage(
            content=json.dumps(
                {
                    "claims": [
                        {"answer": answer, "sources": [{"id": cue.id}]}
                        for cue, answer in zip(rows, ["开头。", "不支持。", "中间。", "结尾。"], strict=True)
                    ]
                }
            )
        )
        fake = Mock()
        fake.invoke.side_effect = [raw, AIMessage(content='{"verdict":"supported","keep":[1,3,4]}')]
        result = reviewed_summary(fake, rows, "总结")
        self.assertTrue(result.brief.startswith("开头。中间。结尾。"))
        self.assertEqual(
            result.markdown,
            "开头。\n\n- 中间。\n- 结尾。\n\n> **关键时间点**  `00:00:00`",
        )
        self.assertEqual([c["sources"][0]["id"] for c in result.claims], ["S0001", "S0003", "S0004"])
        for state, ids in [
            ("unsupported", [1, 3, 4]),
            ("supported", [1, 2, 3]),
            ("supported", [1, 3, 4, 5]),
            ("supported", [1, 1, 4]),
            ("supported", [True, 3, 4]),
            ("chat", [1, 3, 4]),
        ]:
            fake.invoke.side_effect = [raw, AIMessage(content=json.dumps({"verdict": state, "keep": ids}))]
            with self.subTest(state=state, ids=ids), self.assertRaisesRegex(ValueError, "复核未通过"):
                reviewed_summary(MeteredModel(fake, Usage(2)), rows, "总结")

    def test_no_reuse_after_content_or_question_change(self):
        fake = Mock()
        rows = self.rows[:2]
        for question in ("全片总结", "概括主题", "概括主题"):
            fake.invoke.side_effect = [draft("S0001"), verdict(True)]
            reviewed_summary(fake, rows, question, video_id=self.video)
            self.assertEqual(fake.invoke.call_count, 2)
            fake.reset_mock()
            if question == "概括主题":
                rows = [Cue("S0001", 1, 2, "缓存更新")]

    def test_bad_cache_and_changed_number_are_rechecked(self):
        fake = Mock()
        fake.invoke.side_effect = [draft("S0001"), verdict(True)]
        reviewed_summary(fake, self.rows, "主题", video_id=self.video)
        path = next(self.root.rglob("summary-*.json"))
        for raw in ("{", draft("S0001", text="缓存有99个").content):
            path.write_text(raw, encoding="utf8")
            fake.reset_mock()
            verdicts = [draft("S0001"), verdict(True)]
            if raw != "{":
                verdicts.insert(0, verdict(False))
            fake.invoke.side_effect = verdicts
            answer = reviewed_summary(fake, self.rows, "主题", video_id=self.video)
            self.assertNotIn("99", answer.markdown)
            self.assertEqual(fake.invoke.call_count, len(verdicts))

    def test_read_loop_is_bounded_and_can_switch_to_summary(self):
        ctx = ToolContext(uuid4(), self.video)
        row = SessionVideo(
            self.video, "练习", 30000, uuid4(), "READY", "READY", None, "LOCAL", True
        )
        ctx.videos = lambda: [row]
        model = Mock()
        agent = VideoAgent(model, ctx)
        reads = [
            AIMessage(
                content="", tool_calls=[{"name": "get_video_content", "args": {"start_ms": i}, "id": str(i)}]
            )
            for i in range(3)
        ]
        summary = AIMessage(
            content="", tool_calls=[{"name": "create_output", "args": {"type": "summary"}, "id": "new"}]
        )
        model.bind_tools.return_value.invoke.side_effect = [*reads, summary]
        model.invoke.side_effect = [draft("S0001"), verdict(True)]
        with patch(
            "videomind.storage.repositories.SegmentRepository.evidence",
            side_effect=lambda *a, **kw: [(uuid4(), "ASR", kw.get("start_ms", 0), 3000, "缓存")],
        ):
            self.assertIn("缓存。", agent.ask("概括"))
        self.assertEqual(model.bind_tools.return_value.invoke.call_count, 4)
        self.assertEqual(len(agent.evidence), 1)

    def test_no_unchecked_text_or_agent_loop_after_rejection(self):
        ctx = ToolContext(uuid4(), self.video)
        row = SessionVideo(
            self.video, "练习", 30000, uuid4(), "READY", "READY", None, "LOCAL", True
        )
        ctx.videos = lambda: [row]
        model = Mock()
        call = {"id": "a", "name": "create_output", "args": {"type": "summary"}}
        second = {
            "id": "b",
            "name": "create_output",
            "args": {"type": "summary", "video_id": "1", "title": "其他标题"},
        }
        agent_calls = model.bind_tools.return_value.invoke
        agent_calls.return_value = AIMessage(content="", tool_calls=[call, second])
        records = [(uuid4(), "ASR", 0, 1000, "缓存")]
        with patch("videomind.core.tools.SegmentRepository.transcript", return_value=records):
            for ok in (False, True):
                ctx.summaries.clear()
                agent_calls.reset_mock()
                model.invoke.side_effect = [draft("S0001"), verdict(ok), draft("S0001"), verdict(False)]
                agent = VideoAgent(model, ctx)
                answer = agent.ask("概括全片")
                agent_calls.assert_called_once()
                self.assertEqual(bool(agent.evidence), ok)
                self.assertEqual("缓存。" in answer, ok)
                self.assertEqual("复核未通过" in answer, not ok)
