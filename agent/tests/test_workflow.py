"""Workflow 的纯单元测试，不依赖外部模型和数据库。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from videomind.video.media import Cue, Cues
from videomind.workflow.media import MediaInfo, MediaProcessor
from videomind.workflow.pipeline import VideoWorkflow

ROOT = Path(__file__).parent / "fixtures"


class FakeMedia:
    def inspect(self, source):
        return MediaInfo(Path(source), 180_000, True, True, {})

    def subtitles(self, source, **kwargs):
        return Cues([
            Cue("S0001", 0, 30, "第一段内容"),
            Cue("S0002", 91, 120, "第二段内容"),
            Cue("S0003", 151, 180, "第三段内容"),
        ], asr=False)


class FakeTasks:
    def __init__(self):
        self.updates = []

    def update(self, task_id, **fields):
        self.updates.append(fields)


class FakeSegments:
    def __init__(self):
        self.created = []

    def write_batch(self, video_id, task_id, records):
        self.created.extend((r.segment_type, r.start_ms, r.end_ms, r.content) for r in records)
        return [uuid4() for _ in records]


class FakeIndexer:
    def __init__(self):
        self.calls = []

    def index(self, ids, texts):
        self.calls.append((list(ids), list(texts)))
        return len(texts)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="false"))

    def test_visual_windows_keep_spoken_intervals(self):
        from videomind.workflow.analyzer import visual_samples

        self.assertEqual(visual_samples([], 0, 90000), [15, 45, 75])
        self.assertEqual(visual_samples([], 0, 1500), [0.75])
        self.assertEqual(
            visual_samples([Cue("a", 89, 91, "跨段")], 90000, 180000), [106, 136, 165.5]
        )
        self.assertEqual(visual_samples([Cue("a", 75, 80, "讲话")], 0, 90000), [15, 45, 67.5])

    def test_sparse_speech_and_overlapping_subtitles(self):
        from videomind.workflow.analyzer import visual_samples

        self.assertEqual(visual_samples([Cue("s", .5, 1, "短句")], 0, 30000), [15.5])
        self.assertEqual(visual_samples([Cue("b", 8, 19, "乙"), Cue("a", 0, 10, "甲")], 0, 30000), [])
        self.assertEqual(visual_samples([Cue("b", 15, 75, "乙")], 0, 90000), [7.5, 82.5])

    def test_silent_sampling_is_bounded_and_preserves_absolute_time(self):
        from videomind.workflow.analyzer import visual_samples

        with patch.dict("os.environ", VIDEOMIND_VISUAL_FRAMES="2"):
            self.assertEqual(visual_samples([], 90000, 180000), [105, 165])

    def test_ffmpeg_local_and_online_reuse_same_silent_scenes(self):
        import subprocess

        from videomind.storage import cache
        from videomind.video.online import OnlineVideo
        from videomind.workflow.analyzer import visual_samples

        with TemporaryDirectory() as tmp, patch.object(cache, "ROOT", Path(tmp) / "cache"), patch.dict(
            "os.environ", VIDEOMIND_VISUAL_FRAMES="4"
        ):
            clip = Path(tmp) / "sample.mp4"
            graph = ";".join(
                f"color={color}:size=160x90:rate=5:duration=15[c{i}]"
                for i, color in enumerate(("red", "blue", "green", "yellow"))
            ) + ";[c0][c1][c2][c3]concat=n=4:v=1:a=0"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", graph,
                            "-t", "60", str(clip)], check=True, timeout=20)
            local = visual_samples([], 0, 60000, clip)
            self.assertEqual(local, [15, 45])
            remote = OnlineVideo("https://www.bilibili.com/video/BV1xG4y1F7nC")
            with patch.object(remote, "_section", return_value=clip) as download:
                times = visual_samples([], 90000, 150000, remote)
                self.assertEqual(times, [t + 90 for t in local])
                self.assertEqual(sorted(remote.frames(times)), times)
                download.assert_called_once()

    def test_silent_video_indexes_visual_evidence_without_audio(self):
        media, tasks, segments, index = FakeMedia(), FakeTasks(), FakeSegments(), FakeIndexer()
        media.inspect = lambda src: MediaInfo(Path(src), 45000, False, True, {})
        media.subtitles = lambda *a, **kw: Cues([], asr=True)
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=index)
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.workflow.analyzer.analyze_frames",
                return_value=[(15, "a.jpg", "切菜", "字幕"), (37.5, "b.jpg", "装盘", "")],
            ),
        ):
            result = workflow.run("silent.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "READY")
        self.assertTrue(any(r.get("current_stage") == "ANALYZING_FRAMES" for r in tasks.updates))
        self.assertEqual(
            [s[:2] for s in segments.created[:3]],
            [("FRAME_DESCRIPTION", 15000), ("OCR", 15000), ("FRAME_DESCRIPTION", 37500)],
        )
        self.assertEqual(index.calls[0][1][:3], ["切菜", "字幕", "装盘"])
        self.assertIsNone(tasks.updates[-1]["error_message"])

    def test_short_asr_gap_gets_priority_and_remains_visible(self):
        media, tasks, segments = FakeMedia(), FakeTasks(), FakeSegments()
        media.subtitles = lambda *a, **kw: Cues([Cue("a", 0, 30, "原话")], asr=True, gaps=[(30, 37.5)])
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true", VIDEOMIND_VISUAL_FRAMES="1"),
            patch("videomind.workflow.analyzer.analyze_frames", return_value=[(33.75, "a.jpg", "", "标题")]),
        ):
            workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
            result = workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "READY")
        self.assertEqual(segments.created[-1][:2], ("OCR", 33750))
        self.assertIn("语音识别失败：00:00:30.000–00:00:37.500", tasks.updates[-1]["error_message"])

    def test_transcribed_video_keeps_asr_type_and_visual_samples(self):
        media, tasks, segments = FakeMedia(), FakeTasks(), FakeSegments()
        media.inspect = lambda src: MediaInfo(Path(src), 60000, True, True, {})
        media.subtitles = lambda *a, **kw: Cues([Cue("a", 32, 46, "原话")], asr=True)
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.workflow.analyzer.analyze_frames",
                return_value=[(15, "a.jpg", "动作", ""), (53, "b.jpg", "结束", "")],
            ),
        ):
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual([r[0] for r in segments.created[:3]], ["ASR", "FRAME_DESCRIPTION", "FRAME_DESCRIPTION"])
        self.assertEqual(segments.created[0][3], "原话")

    def test_visual_outage_keeps_transcript_and_silent_failure_is_raised(self):
        import httpx
        from openai import PermissionDeniedError

        response = httpx.Response(403, request=httpx.Request("POST", "https://example.org"))
        exc = PermissionDeniedError("denied", response=response, body=None)
        tasks = FakeTasks()
        media = FakeMedia()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=FakeSegments(), indexer=FakeIndexer())
        with patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"), patch(
            "videomind.workflow.pipeline.visual_segments", side_effect=exc
        ):
            result = workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
            self.assertEqual(result.status, "READY")
            self.assertIn("访问被拒绝", tasks.updates[-1]["error_message"])
            media.subtitles = lambda *a, **kw: Cues([], asr=False)
            with self.assertRaises(PermissionDeniedError):
                workflow.run("silent.mp4", video_id=uuid4(), task_id=uuid4())

    def test_disabled_vision_never_submits_frames(self):
        with patch("videomind.workflow.analyzer.analyze_frames") as frames:
            workflow = VideoWorkflow(
                media=FakeMedia(),
                tasks=FakeTasks(),
                segments=FakeSegments(),
                indexer=FakeIndexer(),
            )
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
            frames.assert_not_called()

    def test_transcription_failure_does_not_mark_ready(self):
        from videomind.video.transcription import BlockError

        media = FakeMedia()
        media.subtitles = lambda *a, **kw: (_ for _ in ()).throw(BlockError("HTTP 400 request_id=test"))
        tasks = FakeTasks()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=FakeSegments(), indexer=FakeIndexer())
        with self.assertRaisesRegex(BlockError, "request_id=test"):
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertNotIn("READY", [t.get("status") for t in tasks.updates])

    def test_no_evidence_is_not_ready(self):
        from videomind.video.transcription import BlockError

        media = FakeMedia()
        media.subtitles = lambda *a, **kw: Cues([], asr=False)
        tasks = FakeTasks()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=FakeSegments(), indexer=FakeIndexer())
        with self.assertRaisesRegex(BlockError, "缺少可用"):
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertNotIn("READY", [t.get("status") for t in tasks.updates])

    def test_silent_audio_track_with_vision_still_processes_frames(self):
        media, tasks, segments = FakeMedia(), FakeTasks(), FakeSegments()
        media.inspect = lambda src: MediaInfo(Path(src), 30000, True, True, {})
        media.subtitles = lambda *a, **kw: Cues([], asr=True)
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.workflow.analyzer.analyze_frames",
                return_value=[(15, "a.jpg", "代码画面", "")],
            ),
        ):
            result = workflow.run("silent.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "READY")
        self.assertIn("FRAME_DESCRIPTION", [r[0] for r in segments.created])

    def test_out_of_range_cues_are_dropped_before_clipping(self):
        media, tasks, segments = FakeMedia(), FakeTasks(), FakeSegments()
        media.inspect = lambda src: MediaInfo(Path(src), 2000, True, False, {})
        media.subtitles = lambda *a, **kw: Cues(
            [Cue("a", 0, 1, "在范围内"), Cue("b", 4, 5, "完全超出")], asr=False
        )
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
        result = workflow.run("short.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "READY")
        self.assertEqual(segments.created, [("SUBTITLE", 0, 1000, "在范围内")])

    def test_title_only_cannot_mark_video_ready(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from videomind.storage.repositories import TaskRepository

        media = FakeMedia()
        media.inspect = lambda src: MediaInfo(Path(src), 30000, False, True, {"title": "只有标题"})
        media.subtitles = lambda *a, **kw: Cues([], asr=False)
        tasks = TaskRepository()
        tasks.update = Mock()
        tasks.set_media_info = Mock()
        tasks.progress = Mock(return_value=SimpleNamespace(status="PROCESSING"))
        segments = FakeSegments()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
        with self.assertRaisesRegex(Exception, "缺少可用"):
            workflow.run("title.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertFalse(any(call.kwargs.get("status") == "READY" for call in tasks.update.call_args_list))
        self.assertEqual(segments.created, [])

    def test_paused_task_returns_paused_not_cancelled(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from videomind.storage.repositories import TaskRepository

        tasks = TaskRepository()
        tasks.update = Mock()
        tasks.set_media_info = Mock()
        tasks.progress = Mock(return_value=SimpleNamespace(status="PAUSED"))
        media = FakeMedia()
        media.subtitles = Mock()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=FakeSegments(), indexer=FakeIndexer())
        result = workflow.run("paused.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "PAUSED")
        media.subtitles.assert_not_called()

    def test_empty_srt_is_accepted_as_no_subtitles(self):
        from videomind.video.media import read_srt

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.srt"
            path.write_text("", encoding="utf-8")
            self.assertEqual(read_srt(path), [])

    def test_transcription_stops_between_audio_blocks_when_paused(self):
        import wave

        from videomind.video.transcription import BlockError, recognize

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000) * 31)
            calls = []

            def process(offset, pcm, rate):
                calls.append(offset)
                return []

            with wave.open(str(path), "rb") as wav, self.assertRaises(BlockError):
                list(recognize("mock", wav, process=process, check=lambda: len(calls) >= 1))
        self.assertEqual(len(calls), 1)

    def test_pause_before_visual_analysis_skips_vision(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from videomind.storage.repositories import TaskRepository

        media = FakeMedia()
        media.inspect = lambda src: MediaInfo(Path(src), 60000, True, True, {})
        tasks = TaskRepository()
        tasks.update = Mock()
        tasks.set_media_info = Mock()
        statuses = iter(["PROCESSING", "PAUSED"])
        tasks.progress = Mock(side_effect=lambda task_id: SimpleNamespace(status=next(statuses)))
        segments = FakeSegments()
        workflow = VideoWorkflow(media=media, tasks=tasks, segments=segments, indexer=FakeIndexer())
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch("videomind.workflow.pipeline.visual_segments") as vision,
        ):
            result = workflow.run("paused.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(result.status, "PAUSED")
        vision.assert_not_called()
        self.assertEqual(segments.created, [])

    def test_separate_language_caption_and_same_name_priority(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "video").mkdir()
            (root / "subtitles").mkdir()
            video = root / "video" / "lesson.mp4"
            video.touch()
            track = root / "subtitles" / "lesson.English.txt"
            track.write_bytes((ROOT / "demo.srt").read_bytes())
            with patch("videomind.workflow.media.subtitles", side_effect=AssertionError):
                self.assertEqual(len(MediaProcessor().subtitles(video)), 4)
                video.with_suffix(".srt").write_text(
                    "1\n00:00:00,000 --> 00:00:01,000\n优先", encoding="utf-8"
                )
                self.assertEqual(MediaProcessor().subtitles(video)[0].text, "优先")

    def test_silent_video_without_subtitles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "silent.mp4"
            video.touch()
            with (
                patch("videomind.video.prepare.cache_dir", return_value=root),
                patch(
                    "videomind.video.prepare.streams",
                    return_value={"streams": [{"codec_type": "video"}]},
                ),
            ):
                self.assertEqual(MediaProcessor().subtitles(video), [])

    def test_local_srt_is_a_valid_media_source(self):
        info = MediaProcessor().inspect(ROOT / "demo.srt")
        self.assertEqual(info.metadata["format"], "srt")
        self.assertEqual(info.duration_ms, 16_000)
        self.assertFalse(info.has_video)

    def test_workflow_saves_segments_and_index(self):
        tasks, segments, indexer = FakeTasks(), FakeSegments(), FakeIndexer()
        workflow = VideoWorkflow(
            media=FakeMedia(),
            tasks=tasks,
            segments=segments,
            indexer=indexer,
        )
        result = workflow.run("fixture.mp4", video_id=UUID(int=1), task_id=UUID(int=2))
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.segment_count, 3)
        self.assertEqual(result.indexed_count, 3)
        self.assertEqual(len(segments.created), 3)
        self.assertEqual(
            [t for _, batch in indexer.calls for t in batch],
            ["第一段内容", "第二段内容", "第三段内容"],
        )
        self.assertEqual(tasks.updates[-1]["status"], "READY")


if __name__ == "__main__":
    unittest.main()
