"""长视频摘要的分批、恢复和证据复核。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.context.tokens import ContextBudget
from videomind.core.agent import VideoAgent
from videomind.core.claims import check_numbers, quantities
from videomind.generation.overview import (
    batches,
    present,
    reviewed_summary,
    summary_history,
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

    def test_recovery_does_not_release_rejected_draft(self):
        from videomind.generation.overview import (
            SummaryValidationError,
            recover_summary,
        )

        model = Mock()
        model.invoke.side_effect = [draft("S1"), verdict(False)]
        with self.assertRaises(SummaryValidationError):
            recover_summary(MeteredModel(model, Usage(2)), [Cue("S1", 0, 1, "缓存。")], "概括")
        self.assertEqual(model.invoke.call_count, 2)
        with self.assertRaises(SummaryValidationError):
            recover_summary(MeteredModel(model, Usage(1)), [Cue("S1", 0, 1, "缓存。")], "概括")
        self.assertEqual(model.invoke.call_count, 2)

    def test_extract_timeline_only_from_existing_verified_sources(self):
        from videomind.generation.overview import SummaryValidationError, recover_events

        cues = [Cue("S1", 0, 2, "到达甲地。"), Cue("S2", 60, 65, "到达乙地。")]
        raw = Mock()
        selected = AIMessage(content='{"ids":["S2","S999","S1","S1"]}')
        raw.invoke.side_effect = [
            selected, AIMessage(content='{"keep":["S2","S1"]}'), selected, verdict(False)
        ]
        model = MeteredModel(raw, Usage(4))
        result = recover_events(model, cues, "按顺序列出路线")
        self.assertLess(result.markdown.index("甲地"), result.markdown.index("乙地"))
        self.assertEqual(len(result.claims), 2)
        with self.assertRaises(SummaryValidationError):
            recover_events(model, cues, "按顺序列出路线")

    def test_models_are_not_quantities(self):
        for spoken, version in [
            ("GPT four", "GPT-4"),
            ("gpt2", "GPT-2"),
            ("GPT two", "GPT-2"),
            ("Qwen 3", "Qwen-3"),
        ]:
            check_numbers(version, [spoken])
            self.assertFalse(quantities(version))
        check_numbers("价格5万元", ["50000元"])
        for answer, quote in [
            ("GPT-4", "GPT-2"),
            ("GPT-4", "4种方法"),
            ("GPT-4", "-4"),
            ("GPT-4", "GPT-4o"),
            ("-4", "4"),
            ("5%", "5"),
            ("5万元", "5元"),
            ("2", "GPT-2"),
        ]:
            with self.subTest(answer=answer, quote=quote), self.assertRaises(ValueError):
                check_numbers(answer, [quote])

    def test_packets_by_tokens_preserve_long_cue(self):
        self.assertEqual(len(list(batches(self.rows, 16000))), 1)
        cue = Cue("S0001", 0, 200, "中英演示 video " * 1500)
        parts = [item for batch in batches([cue], 200) for item in batch]
        self.assertEqual(len({c.id for c in parts}), len(parts))
        self.assertEqual("".join(c.text for c in parts), cue.text)

    def test_restart_and_scope(self):
        def run(fake, scope="a"):
            model = MeteredModel(fake, Usage(), ContextBudget(5400))
            return reviewed_summary(model, self.rows, "总结", video_id=self.video, scope=scope)

        fake = Mock()
        fake.invoke.side_effect = [draft("S0001"), OSError("network")]
        with self.assertRaises(OSError):
            run(fake)
        fake = Mock()
        fake.invoke.side_effect = [draft("S0009"), draft("S0001", "S0009"), verdict(True)]
        self.assertIn("缓存", run(fake).brief)
        self.assertIn("第 2/2", fake.invoke.call_args_list[0].args[0][1].content)
        self.assertEqual(fake.invoke.call_count, 3)
        fake = Mock()
        fake.invoke.side_effect = [verdict(True)]
        run(fake)
        self.assertEqual(fake.invoke.call_count, 1)
        fake.invoke.side_effect = OSError("cache miss")
        with self.assertRaises(OSError):
            run(fake, "another session")
        self.assertIn("第 1/2", fake.invoke.call_args.args[0][1].content)
        self.assertIn(cache.digest(str(self.video)), cache.keys_for(self.video, "missing", "LOCAL"))
        self.assertEqual(len(cache.inventory(cache.folder("videos", cache.digest(str(self.video))))[0]), 3)

    def test_repeated_summary_reuses_draft_and_reviews_only_new_wording(self):
        fake = Mock()
        fake.invoke.side_effect = [
            draft("S0001"), verdict(True), draft("S0001", text="重点是缓存。"), verdict(True), verdict(True)
        ]
        def run(history=()):
            return reviewed_summary(fake, self.rows, "视频讲了什么", video_id=self.video, history=history)

        first = run()
        second = run([("视频讲了什么", first.markdown), ("缓存是什么", "旧回答")])
        self.assertNotEqual(first.brief, second.brief)
        self.assertIn("重点是缓存", second.brief)
        self.assertEqual(first.claims[0]["sources"], second.claims[0]["sources"])
        rewrite = json.loads(fake.invoke.call_args_list[2].args[0][1].content)
        self.assertEqual(rewrite["recent"][-1][0], "缓存是什么")
        self.assertEqual(list(rewrite["evidence"]), ["S0001"])
        self.assertNotIn("旧回答", fake.invoke.call_args_list[3].args[0][1].content)
        self.assertEqual(run().brief, first.brief)
        self.assertEqual(fake.invoke.call_count, 5)
        self.assertEqual(len(list(self.root.rglob("summary-*.json"))), 1)

    def test_rewrite_cannot_replace_cached_facts_or_skip_review(self):
        for failure in ([draft("S0002")], [draft("S0001", text="不相关。"), verdict(False)], [TimeoutError()]):
            fake = Mock()
            fake.invoke.side_effect = [draft("S0001"), *failure, verdict(True)]
            result = reviewed_summary(fake, self.rows, "总结", history=[("总结", "旧稿")])
            self.assertEqual(result.brief.splitlines()[0], "缓存。")
            self.assertEqual(fake.invoke.call_count, 2 + len(failure))

    def test_summary_history_is_task_scoped_and_includes_followup(self):
        row = SimpleNamespace(id=self.video, task_id=uuid4())
        def turn(q, task=row.task_id, invalid=False):
            return SimpleNamespace(scope=[row.id], question=q, answer="旧稿", invalidated=invalid,
                                   evidence=[{"task_id": str(task)}])
        history = [turn("总结", uuid4()), turn("总结", invalid=True), turn("人物是谁")]
        self.assertFalse(summary_history(history, row, "总结"))
        self.assertEqual(summary_history([turn("总结"), *history], row, "总结"),
                         (("总结", "旧稿"), ("人物是谁", "旧稿")))

    def test_verbatim_or_rejected_rewrite_falls_back_to_verified_timeline(self):
        for reviews in ([verdict(True)], [verdict(False), verdict(True)]):
            video = uuid4()
            fake = Mock()
            fake.invoke.side_effect = [draft("S0001"), verdict(True), draft("S0001"), *reviews]
            first = reviewed_summary(fake, self.rows, "总结", video_id=video)
            repeat = reviewed_summary(fake, self.rows, "总结", video_id=video,
                                      history=[("总结", "## 视频标题\n\n" + first.markdown)])
            self.assertNotEqual(first.markdown, repeat.markdown)
            self.assertIn("00:00:01", repeat.markdown)
            self.assertEqual(first.brief, repeat.brief)
            self.assertEqual(first.claims, repeat.claims)

    def test_low_budget_prefers_review_over_optional_rewrite(self):
        fake = Mock()
        fake.invoke.side_effect = [draft("S0001"), verdict(True)]
        result = reviewed_summary(MeteredModel(fake, Usage(2)), self.rows, "总结", history=[("总结", "旧稿")])
        self.assertIn("缓存。", result.brief)
        self.assertEqual(fake.invoke.call_count, 2)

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

    def test_numeric_retry_uses_only_small_window(self):
        model = Mock()
        model.invoke.side_effect = [draft("S0001", text="有5个"), draft("S0001"), verdict(True)]
        reviewed_summary(model, self.rows, "总结")
        self.assertNotIn("S0016", model.invoke.call_args_list[1].args[0][-1].content)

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
            fake.invoke.side_effect = [draft("S0001"), verdict(True)]
            reviewed_summary(fake, self.rows, "主题", video_id=self.video)
            self.assertEqual(fake.invoke.call_count, 2)

    def test_read_loop_is_bounded_and_can_switch_to_summary(self):
        ctx = ToolContext(uuid4(), self.video)
        row = SessionVideo(
            self.video, "练习", 30000, uuid4(), "READY", "READY", 1, 1, None, [[0, 30000]], "LOCAL", True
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
            return_value=[(uuid4(), "ASR", 0, 3000, "缓存")],
        ):
            self.assertIn("缓存。", agent.ask("概括"))
        self.assertEqual(
            {t.name for t in model.bind_tools.call_args.args[0]},
            {"load_video", "get_frames", "create_output", "create_visualization"},
        )
        self.assertEqual(len(agent.evidence), 1)

    def test_no_unchecked_text_or_agent_loop_after_rejection(self):
        ctx = ToolContext(uuid4(), self.video)
        row = SessionVideo(
            self.video, "练习", 30000, uuid4(), "READY", "READY", 1, 1, None, [[0, 30000]], "LOCAL", True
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
