"""Workflow 的纯单元测试，不依赖外部模型和数据库。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import UUID, uuid4

from videomind.video.media import Cue
from videomind.workflow.media import MediaInfo, MediaProcessor
from videomind.workflow.pipeline import VideoWorkflow

ROOT = Path(__file__).parent / "fixtures"


class FakeMedia:
    def inspect(self, source):
        return MediaInfo(Path(source), 180_000, True, True, {})

    def subtitles(self, source, **kwargs):
        return [
            Cue("S0001", 0, 30, "第一段内容"),
            Cue("S0002", 91, 120, "第二段内容"),
            Cue("S0003", 151, 180, "第三段内容"),
        ]


class FakeTasks:
    def __init__(self):
        self.updates = []

    def update(self, task_id, **fields):
        self.updates.append(fields)


class FakeParts:
    def __init__(self):
        self.created = []

    def create(self, task_id, video_id, part_number, start_ms, end_ms, **kwargs):
        part_id = uuid4()
        self.created.append((part_number, start_ms, end_ms, kwargs["status"]))
        return part_id

    def update(self, part_id, status, **kwargs):
        pass


class FakeSegments:
    def __init__(self):
        self.created = []

    def write_batch(self, video_id, part_id, records):
        return [self.create(video_id, *r[:4]) for r in records]

    def create(self, video_id, segment_type, start_ms, end_ms, content, **kwargs):
        segment_id = uuid4()
        self.created.append((segment_type, start_ms, end_ms, content))
        return segment_id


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

    def test_small_local_action_survives_static_background(self):
        from videomind.workflow.analyzer import _select

        blank = bytes([80]) * (32*18*3)
        moving = bytearray(blank)
        for y in range(6,10):
            for x in range(12,16):
                pos = (y*32+x)*3
                moving[pos:pos+3] = bytes([180])*3
        frames = [blank]*10 + [bytes(moving)]*6 + [blank]*10
        times = _select(frames, 90, [(90000,116000)], 3)
        self.assertTrue(any(t < 100 for t in times))
        self.assertTrue(any(100 <= t < 106 for t in times))
        self.assertLessEqual(len(times),3)
        self.assertEqual(len(_select([blank]*26,90,[(90000,116000)],3)),1)

    def test_separate_silent_windows_have_independent_coverage(self):
        from videomind.workflow.analyzer import _select

        frames = [bytes([90])*32]*60
        times = _select(frames, 0, [(0,15000),(45000,60000)], 2)
        self.assertEqual(times,[7,52])

    def test_flash_does_not_count_as_local_action(self):
        from videomind.workflow.analyzer import _select

        a, b = bytes([50])*32, bytes([210])*32
        result = _select([a]*9+[b]+[a]*9,0,[(0,19000)],4)
        self.assertNotIn(9,result)
        self.assertEqual(len(result),1)

    def test_dense_changes_do_not_starve_late_windows(self):
        from videomind.workflow.analyzer import _select

        frames = [bytes([v])*32 for v in (20,220,120,200,80,100,140,160) for _ in range(8)]
        result = _select(frames,0,[(0,64000)],4)
        self.assertEqual({t//16 for t in result}, {0,1,2,3})

    def test_adaptive_scenes_and_limit(self):
        from videomind.workflow.analyzer import visual_samples

        images = [bytes([v]) * 32 for v in [20] * 10 + [21] * 10 + [110] * 10 + [200] * 10]
        with patch("videomind.workflow.analyzer._preview", return_value=images), patch.dict(
            "os.environ", VIDEOMIND_VISUAL_FRAMES_PER_PART="3"
        ):
            self.assertEqual(visual_samples([], 90000, 130000, Path(__file__)), [100, 115, 125])
            with patch.dict("os.environ", VIDEOMIND_VISUAL_FRAMES_PER_PART="2"):
                self.assertEqual(len(visual_samples([], 90000, 130000, Path(__file__))), 2)
            with patch("videomind.workflow.analyzer._preview", side_effect=OSError):
                self.assertEqual(visual_samples([], 90000, 130000, Path(__file__)), [105, 125])

    def test_ffmpeg_local_and_online_reuse_same_silent_scenes(self):
        import subprocess

        from videomind.storage import cache
        from videomind.video.online import OnlineVideo
        from videomind.workflow.analyzer import visual_samples

        with TemporaryDirectory() as tmp, patch.object(cache, "ROOT", Path(tmp) / "cache"), patch.dict(
            "os.environ", VIDEOMIND_VISUAL_FRAMES_PER_PART="4"
        ):
            clip = Path(tmp) / "sample.mp4"
            graph = ";".join(
                f"color={color}:size=160x90:rate=5:duration=7.5[c{i}]"
                for i, color in enumerate(("red", "blue", "green", "yellow"))
            ) + ";[c0][c1][c2][c3]concat=n=4:v=1:a=0"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", graph,
                            "-t", "30", str(clip)], check=True, timeout=20)
            local = visual_samples([], 0, 30000, clip)
            self.assertEqual([int(t / 7.5) for t in local], [0, 1, 2, 3])
            remote = OnlineVideo("https://www.bilibili.com/video/BV1xG4y1F7nC")
            with patch.object(remote, "_section", return_value=clip) as download:
                times = visual_samples([], 90000, 120000, remote)
                self.assertEqual(times, [t + 90 for t in local])
                self.assertEqual(sorted(remote.frames(times)), times)
                download.assert_called_once()

    def test_silent_video_indexes_visual_evidence_without_audio(self):
        media, tasks, segments, index = (
            FakeMedia(),
            FakeTasks(),
            FakeSegments(),
            FakeIndexer(),
        )
        media.inspect = lambda src: MediaInfo(Path(src), 45000, False, True, {})
        media.subtitles = lambda *a, **kw: []
        workflow = VideoWorkflow(
            media=media,
            tasks=tasks,
            parts=FakeParts(),
            segments=segments,
            indexer=index,
        )
        with (
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.workflow.analyzer.analyze_frames",
                return_value=[
                    (15, "a.jpg", "切菜", "字幕"),
                    (37.5, "b.jpg", "装盘", ""),
                ],
            ) as frames,
        ):
            result = workflow.run("silent.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(frames.call_args.args[1], [15, 37.5])
        self.assertEqual(result.status, "READY")
        self.assertTrue(
            any(r.get("current_stage") == "ANALYZING_FRAMES" for r in tasks.updates)
        )
        self.assertEqual(
            [s[:2] for s in segments.created[:3]],
            [
                ("FRAME_DESCRIPTION", 15000),
                ("OCR", 15000),
                ("FRAME_DESCRIPTION", 37500),
            ],
        )
        self.assertEqual(index.calls[0][1][:3], ["切菜", "字幕", "装盘"])
        self.assertIsNone(tasks.updates[-1]["error_message"])

    def test_mixed_part_detects_speech_before_transcription(self):
        from videomind.video.segments import Segments

        media, segments = FakeMedia(), FakeSegments()
        with (
            TemporaryDirectory() as tmp,
            patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.workflow.analyzer.analyze_frames",
                return_value=[(15, "a.jpg", "动作", ""), (53, "b.jpg", "结束", "")],
            ) as frames,
        ):
            stream = Segments(Path("test.mp4"), Path(tmp), 60, "mock")
            media.subtitles = lambda *args, **kwargs: stream

            def transcribe(number):
                self.assertEqual(number, 0)
                return [Cue("a", 32, 46, "原话")]

            stream.transcribe = transcribe
            workflow = VideoWorkflow(
                media=media,
                tasks=FakeTasks(),
                parts=FakeParts(),
                segments=segments,
                indexer=FakeIndexer(),
            )
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
        self.assertEqual(frames.call_args.args[1], [15, 53])
        self.assertEqual(
            [r[0] for r in segments.created[:2]], ["ASR", "FRAME_DESCRIPTION"]
        )

    def test_visual_outage_keeps_transcript_but_does_not_fake_silent_coverage(self):
        import httpx
        from openai import PermissionDeniedError

        response = httpx.Response(403, request=httpx.Request("POST","https://example.org"))
        exc = PermissionDeniedError("denied", response=response, body=None)
        tasks = FakeTasks()
        media = FakeMedia()
        workflow = VideoWorkflow(media=media, tasks=tasks, parts=FakeParts(), segments=FakeSegments(),
                                 indexer=FakeIndexer())
        with patch.dict("os.environ", DASHSCOPE_VISION_ENABLED="true"), patch(
            "videomind.workflow.pipeline.visual_segments", side_effect=exc
        ):
            result = workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
            self.assertEqual(result.status, "READY")
            self.assertIn("访问被拒绝", tasks.updates[-1]["error_message"])
            media.subtitles = lambda *a, **kw: []
            with self.assertRaises(PermissionDeniedError):
                workflow.run("silent.mp4", video_id=uuid4(), task_id=uuid4())

    def test_disabled_vision_never_submits_frames(self):
        with patch("videomind.workflow.analyzer.analyze_frames") as frames:
            workflow = VideoWorkflow(
                media=FakeMedia(),
                tasks=FakeTasks(),
                parts=FakeParts(),
                segments=FakeSegments(),
                indexer=FakeIndexer(),
            )
            workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
            frames.assert_not_called()

    def test_rejected_part_is_retried_after_other_parts(self):
        from videomind.video.segments import Segments
        from videomind.video.transcription import BlockError
        from videomind.workflow.worker import retry_delay

        for recovered in (True, False):
            with TemporaryDirectory() as tmp:
                media = FakeMedia()
                stream = Segments(
                    Path("test.mp4"), Path(tmp), 180, "mock", track="auto"
                )
                media.subtitles = lambda *a, stream=stream, **kw: stream
                calls = []

                def recognize(n, *, compensate=False, calls=calls, recovered=recovered):
                    calls.append((n, compensate))
                    if n == 0 and not (compensate and recovered):
                        raise BlockError("HTTP 400 request_id=test")
                    return [Cue("S1", n * 90, n * 90 + 2, "内容")]

                stream.transcribe = recognize
                tasks = FakeTasks()
                workflow = VideoWorkflow(
                    media=media,
                    tasks=tasks,
                    parts=FakeParts(),
                    indexer=FakeIndexer(),
                    segments=FakeSegments(),
                )
                if recovered:
                    result = workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
                    self.assertEqual(result.completed_parts, 2)
                else:
                    with self.assertRaisesRegex(
                        BlockError, "request_id=test"
                    ) as caught:
                        workflow.run("test.mp4", video_id=uuid4(), task_id=uuid4())
                    self.assertIsNone(retry_delay(caught.exception, 1))
                    self.assertFalse(
                        any(t.get("status") == "READY" for t in tasks.updates)
                    )
                self.assertEqual(calls, [(0, False), (1, False), (0, True)])

    def test_audio_gap_is_visible_and_never_claims_missing_words(self):
        from videomind.video.segments import Segments
        from videomind.workflow.analyzer import SegmentDraft

        with TemporaryDirectory() as tmp:
            media = FakeMedia()
            stream = Segments(Path("test.mp4"), Path(tmp), 180, "mock", track="auto")
            stream.missing_audio[0] = [[60000,65000]]
            stream.cached = lambda n: (Cue("S1",n*90,n*90+2,"其他语音"),)
            media.subtitles = lambda *a,**kw: stream
            for visual in (False, True):
                tasks = FakeTasks()
                segments = FakeSegments()
                flow = VideoWorkflow(media=media,tasks=tasks,parts=FakeParts(),segments=segments,indexer=FakeIndexer())
                with (
                    patch.dict("os.environ", DASHSCOPE_VISION_ENABLED=str(visual)),
                    patch("videomind.workflow.pipeline.visual_samples", return_value=[10,25,40,85]),
                    patch("videomind.workflow.pipeline.visual_segments", side_effect=lambda video,times: [
                        SegmentDraft("FRAME_DESCRIPTION", int(t*1000), int(t*1000)+1, "可见木块")
                        for t in times]) as frames,
                ):
                    result = flow.run("test.mp4",video_id=uuid4(),task_id=uuid4())
                self.assertEqual((result.status,result.completed_parts),("READY",2))
                warning = tasks.updates[-1]["error_message"]
                self.assertIn("00:01:00.000–00:01:05.000",warning)
                self.assertIn("HTTP 400",warning)
                self.assertEqual(len([r for r in segments.created if r[0]=="ASR"]),2)
                if visual:
                    self.assertIn(62.5,frames.call_args_list[0].args[1])
                    self.assertIn("画面补充",warning)
                else:
                    frames.assert_not_called()
                    self.assertIn("未取得对应画面",warning)

    def test_total_audio_rejection_without_evidence_is_not_ready(self):
        from videomind.video.segments import Segments
        from videomind.video.transcription import BlockError

        with TemporaryDirectory() as tmp:
            media = FakeMedia()
            stream = Segments(Path("test.mp4"), Path(tmp), 180, "mock", track="auto")
            stream.missing_audio = {0:[[0,90000]],1:[[90000,180000]]}
            stream.cached = lambda n: ()
            media.subtitles = lambda *a,**kw: stream
            tasks = FakeTasks()
            flow = VideoWorkflow(media=media,tasks=tasks,parts=FakeParts(),segments=FakeSegments(),indexer=FakeIndexer())
            with self.assertRaisesRegex(BlockError,"全部分段"):
                flow.run("test.mp4",video_id=uuid4(),task_id=uuid4())
            self.assertNotIn("READY",[t.get("status") for t in tasks.updates])

    def test_parallel_local_transcription_commits_in_order(self):
        import os
        from threading import Barrier

        from videomind.video.segments import Segments

        barrier = Barrier(2, timeout=4)
        media = FakeMedia()
        segments = FakeSegments()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, VIDEOMIND_ASR_CONCURRENCY="2"),
        ):
            stream = Segments(Path("sample.mp4"), Path(tmp), 180, "mock")
            media.subtitles = lambda *args, **kwargs: stream

            def recognize(number):
                barrier.wait()
                start, end = stream.bounds(number)
                return [Cue(str(number), start, end, str(number))]

            stream.transcribe = recognize
            workflow = VideoWorkflow(
                media=media,
                segments=segments,
                tasks=FakeTasks(),
                parts=FakeParts(),
                indexer=FakeIndexer(),
            )
            result = workflow.run("sample.mp4", video_id=uuid4(), task_id=uuid4())
            self.assertEqual(result.completed_parts, 2)
            self.assertEqual(
                [x[1] for x in segments.created if x[0] == "ASR"], [0, 90000]
            )

    def test_separate_language_caption_and_same_name_priority(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "video").mkdir()
            (root / "subtitles").mkdir()
            video = root / "video" / "lesson.mp4"
            video.touch()
            track = root / "subtitles" / "lesson.English.txt"
            track.write_bytes((ROOT / "demo.srt").read_bytes())
            with patch(
                "videomind.workflow.media.subtitles", side_effect=AssertionError
            ):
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

    def test_workflow_saves_parts_segments_and_index(self):
        tasks, parts, segments, indexer = (
            FakeTasks(),
            FakeParts(),
            FakeSegments(),
            FakeIndexer(),
        )
        workflow = VideoWorkflow(
            media=FakeMedia(),
            tasks=tasks,
            parts=parts,
            segments=segments,
            indexer=indexer,
        )
        result = workflow.run(
            "fixture.mp4",
            video_id=UUID(int=1),
            task_id=UUID(int=2),
        )
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.total_parts, 2)
        self.assertEqual(result.completed_parts, 2)
        self.assertEqual(result.segment_count, 3)
        self.assertEqual(result.indexed_count, 3)
        self.assertEqual(len(parts.created), 2)
        self.assertEqual(len(segments.created), 3)
        self.assertEqual(
            [t for _, batch in indexer.calls for t in batch],
            ["第一段内容", "第二段内容", "第三段内容"],
        )
        self.assertEqual(tasks.updates[-1]["status"], "READY")


if __name__ == "__main__":
    unittest.main()
