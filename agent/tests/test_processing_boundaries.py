import io
import json
import threading
import time
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext, duration_extremes
from videomind.core.agent import VideoAgent
from videomind.core.evidence import check_answer
from videomind.core.planner import split_questions
from videomind.runtime.model import MeteredModel, ModelDeadline, Usage
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue
from videomind.video.transcription import recognize


class AudioBoundaryTests(unittest.TestCase):
    def decode(self, samples, maximum):
        stream = io.BytesIO()
        raw = b"\x31\x21" * samples
        with wave.open(stream, "wb") as writer:
            writer.setparams((1, 2, 16000, 0, "NONE", ""))
            writer.writeframes(raw)
        stream.seek(0)
        blocks = []

        def save(offset, data, rate):
            self.assertTrue(data)
            self.assertEqual(offset, sum(blocks))
            self.assertLessEqual(len(data), 30 * rate * 2)
            blocks.append(len(data) // 2)
            return [(0, len(data) / 2 / rate, "text")]

        with wave.open(stream, "rb") as wav:
            cues = list(recognize("mock", wav, process=save, max_frames=maximum))
        self.assertAlmostEqual(cues[-1][1], sum(blocks) / 16000)
        return blocks

    def test_decode_overshoot_does_not_make_fourth_request(self):
        for extra in (0, 3, 5, 29):
            with self.subTest(extra=extra):
                self.assertEqual(self.decode(1440000 + extra, 1440000), [480000] * 3)

    def test_true_tail_preserved_without_padding_or_gaps(self):
        for samples in (480003, 960029, 1440005, 1439997, 7999):
            with self.subTest(samples=samples):
                blocks = self.decode(samples, None)
                self.assertEqual(sum(blocks), samples)
                if samples >= 8000:
                    self.assertGreaterEqual(min(blocks), 8000)


class DeadlineTests(unittest.TestCase):
    def test_shared_deadline_no_second_request(self):
        ready = threading.Event()
        release = threading.Event()

        def slow(messages):
            ready.set()
            release.wait(3)
            return AIMessage(content="late")

        raw = Mock()
        raw.invoke.side_effect = slow
        model = MeteredModel(raw, Usage())
        child = MeteredModel(raw, model.usage)
        model.usage.deadline = time.perf_counter() + 0.3
        try:
            with self.assertRaises(ModelDeadline):
                model.invoke([])
            self.assertTrue(ready.is_set())
            self.assertEqual(child.remaining, 0)
            with self.assertRaises(ModelDeadline):
                child.invoke([])
            self.assertEqual(model.usage.calls, 1)
        finally:
            release.set()

    def test_failed_generation_rechecks_original_sources(self):
        data = Mock()
        data.bind_tools.return_value.invoke.side_effect = [
            AIMessage(
                content="",
                tool_calls=[{"id": "read", "name": "get_video_content", "args": {}}],
            ),
            ValueError("incomplete response"),
        ]
        data.invoke.side_effect = [
            AIMessage(
                content='{"claims":[{"answer":"冷却","sources":[{"id":"S0001"}]}]}'
            ),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        row = SessionVideo(
            uuid4(),
            "示例",
            10000,
            uuid4(),
            "READY",
            "READY",
            1,
            1,
            None,
            [[0, 10000]],
            "LOCAL",
            False,
        )
        ctx = ToolContext(uuid4(), row.id)
        ctx.videos = lambda: [row]
        agent = VideoAgent(MeteredModel(data, Usage()), ctx)
        with patch(
            "videomind.context.session.SegmentRepository.evidence",
            return_value=[(uuid4(), "SUBTITLE", 0, 3000, "冷却")],
        ):
            self.assertEqual(agent.ask("采取了什么处理？"), "冷却")
        self.assertEqual(len(agent.evidence), 1)
        self.assertEqual(data.invoke.call_count, 2)


class ComparisonTests(unittest.TestCase):
    def test_extremes_preserve_order_ties_and_millisecond_carry(self):
        rows = [
            SimpleNamespace(duration_ms=t) for t in [120000, 179900, 120000, 140000]
        ]
        result = duration_extremes(rows)
        self.assertIn("视频 2", result)
        self.assertIn("视频 1, 3", result)
        self.assertIn("00:59.900", result)
        self.assertIn("1 分 0 秒", result)
        self.assertIn("相同", duration_extremes(rows[::2]))
        rows[0].duration_ms = None
        self.assertIn("未知", duration_extremes(rows))

    def test_single_coordinate_stays_with_all_its_fields(self):
        self.assertEqual(
            split_questions("在 03:19 这页，标题是什么？有哪些选项？按钮是什么？"),
            ("", []),
        )
        self.assertEqual(
            len(split_questions("01:10 是什么？02:10 是什么？03:10 是什么？")[1]), 3
        )

    def test_repair_reverified_and_failure_keeps_grounded_part(self):
        row = SimpleNamespace(id=uuid4(), task_id=uuid4(), title="示例")
        ctx = ToolContext(uuid4(), row.id)
        ctx.videos = lambda: [row]
        ctx.touched.add(row.id)
        ctx.record(row, "F1", "FRAME", 1000, 1000)
        ctx.seen["F1"] = Cue("F1", 1, 1, "白板，按钮为保存")
        ctx.visible = {"F1"}
        draft = {"answer": "白板", "sources": [{"id": "F1"}]}
        for verdict in ("supported", "unsupported"):
            with self.subTest(verdict=verdict):
                model = Mock()
                model.invoke.side_effect = [
                    AIMessage(content='{"verdict":"supported","incomplete":true}'),
                    AIMessage(
                        content='{"claims":[{"answer":"白板，按钮为保存","sources":[{"id":"F1"}]}]}'
                    ),
                    AIMessage(content=json.dumps({"verdict": verdict})),
                ]
                answer, refs = check_answer(
                    model, "物品和按钮文字？", draft, ctx, complete=True
                )
                self.assertIn("白板", answer)
                self.assertEqual("保存" in answer, verdict == "supported")
                self.assertEqual(model.invoke.call_count, 3)
                self.assertEqual(refs[0]["start_ms"], 1000)

    def test_summary_comparison_rejects_misrouted_targets(self):
        from videomind.core.planner import plan_parallel_reads

        ctx = ToolContext(uuid4(), question="这两场分享分别适合谁？")
        rows = [
            SimpleNamespace(id=uuid4(), title=title)
            for title in ("科学", "艺术", "音乐")
        ]
        ctx.videos = lambda: rows
        ctx.select = lambda n: rows[int(n) - 1]
        calls = [
            {"name": "create_output", "args": {"type": "summary", "video_id": i}}
            for i in ["1", "3"]
        ]
        raw = Mock()
        model = MeteredModel(raw, Usage())
        for other, expected in [(2, {}), (3, {1: "甲", 3: "乙"})]:
            raw.invoke.return_value = AIMessage(
                content=json.dumps(
                    {
                        "comparison": [
                            {"video": 1, "question": "甲"},
                            {"video": other, "question": "乙"},
                        ]
                    }
                )
            )
            self.assertEqual(plan_parallel_reads(model, ctx, calls), expected)
        raw.invoke.return_value = AIMessage(content="{}")
        self.assertFalse(plan_parallel_reads(model, ctx, calls))

    def test_duration_all_includes_range_without_llm_math(self):
        from videomind.core.tools import build_tools

        rows = [
            SimpleNamespace(id=uuid4(), title=f"clip {i}", duration_ms=ms)
            for i, ms in enumerate((153000, 730200, 20700))
        ]
        ctx = ToolContext(uuid4(), rows[-1].id, question="哪个最长，相差多久？")
        ctx.videos = lambda: rows
        tool = next(t for t in build_tools(ctx) if t.name == "load_video")
        text = tool.invoke({"action": "duration", "video_id": "all"})
        self.assertIn("最长为视频 2，最短为视频 3", text)
        self.assertIn("11:49.500", text)
        self.assertEqual(ctx.current_video_id, rows[-1].id)
