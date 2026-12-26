"""v24 Workflow 的纯单元测试，不依赖外部模型和数据库。"""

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


class V24WorkflowTests(unittest.TestCase):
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
                patch("videomind.video.prepare.streams", return_value={"streams": [{"codec_type": "video"}]}),
            ):
                self.assertEqual(MediaProcessor().subtitles(video), [])

    def test_local_srt_is_a_valid_media_source(self):
        info = MediaProcessor().inspect(ROOT / "demo.srt")
        self.assertEqual(info.metadata["format"], "srt")
        self.assertEqual(info.duration_ms, 16_000)
        self.assertFalse(info.has_video)

    def test_workflow_saves_parts_segments_and_index(self):
        tasks, parts, segments, indexer = FakeTasks(), FakeParts(), FakeSegments(), FakeIndexer()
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
            [t for _, batch in indexer.calls for t in batch], ["第一段内容", "第二段内容", "第三段内容"]
        )
        self.assertEqual(tasks.updates[-1]["status"], "READY")


if __name__ == "__main__":
    unittest.main()
