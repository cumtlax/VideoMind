import io
import threading
import time
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.evidence import check_answer
from videomind.runtime.model import MeteredModel, ModelDeadline, Usage
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue
from videomind.video.transcription import AudioRejected, BlockError, recognize


class AudioBoundaryTests(unittest.TestCase):
    def test_split_rejected_block_and_keep_absolute_time(self):
        wav = Mock()
        wav.getframerate.return_value = 16000
        wav.getnchannels.return_value = 1
        wav.getsampwidth.return_value = 2
        wav.getnframes.return_value = 60 * 16000
        wav.readframes.side_effect = lambda count: bytes(count * 2)
        gaps = []

        def process(offset, pcm, rate):
            if offset == 0 or offset == 120000:
                raise AudioRejected("400")
            return [(0, len(pcm) / (2 * rate), "ok")]

        rows = list(recognize("mock", wav, process=process, gaps=gaps))
        self.assertEqual(rows, [(15, 30, "ok"), (30, 60, "ok")])
        self.assertEqual(gaps, [(0, 15)])
        with self.assertRaisesRegex(BlockError, "语音识别失败.*400"):
            list(recognize("mock", wav, process=Mock(side_effect=AudioRejected("400")), gaps=[]))
        stop = Mock(side_effect=BlockError("cancel"))
        with self.assertRaisesRegex(BlockError, "cancel"):
            list(recognize("mock", wav, process=stop, gaps=[]))
        stop.assert_called_once()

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
            AIMessage(content='{"claims":[{"answer":"冷却","sources":[{"id":"S0001"}]}]}'),
        ]
        row = SessionVideo(
            uuid4(),
            "示例",
            10000,
            uuid4(),
            "READY",
            "READY",
            None,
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
        self.assertEqual(data.bind_tools.return_value.invoke.call_count, 3)
        data.invoke.assert_not_called()


class VideoMetadataTests(unittest.TestCase):

    def test_visible_frame_needs_no_second_model_call(self):
        row = SimpleNamespace(id=uuid4(), task_id=uuid4(), title="示例")
        ctx = ToolContext(uuid4(), row.id)
        ctx.videos = lambda: [row]
        ctx.touched.add(row.id)
        ctx.record(row, "F1", "FRAME", 1000, 1000)
        ctx.seen["F1"] = Cue("F1", 1, 1, "白板，按钮为保存")
        ctx.visible = {"F1"}
        draft = {"answer": "白板", "sources": [{"id": "F1"}]}
        model = Mock()
        answer, refs = check_answer(model, "物品和按钮文字？", draft, ctx, mode="visual")
        self.assertEqual(answer, "白板")
        self.assertEqual(refs[0]["start_ms"], 1000)
        model.invoke.assert_not_called()
