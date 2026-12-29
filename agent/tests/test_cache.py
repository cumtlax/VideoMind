"""所有清理测试在独立临时目录中完成。"""

import os
import time
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from videomind.cli.app import VideoMindCLI
from videomind.service import ChatService
from videomind.storage import cache
from videomind.video.online import OnlineVideo
from videomind.video.prepare import cache_dir
from videomind.video.segments import Segments


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(tmp))
        self.video = Path("lesson.mp4")
        self.video.write_bytes(b"original")
        self.key = cache.local_key(self.video)
        self.jpg = b"\xff\xd8sample\xff\xd9"

    def test_migration_preserves_valid_silence_and_remote_frame(self):
        old = cache.ROOT / self.key
        stream = Segments(self.video, old, 90, "fun-asr-realtime")
        (stream.folder / "0.json").write_text('{"range":[0,90],"cues":[]}')
        online = OnlineVideo("https://example.com/movie")
        (online.folder / "frame-1000.jpg").write_bytes(self.jpg)
        self.assertEqual(cache.migrate(), 2)
        self.assertEqual(cache.migrate(), 0)
        current = Segments(self.video, cache_dir(self.video), 90, "fun-asr-realtime")
        self.assertEqual(current.cached(0), ())
        self.assertEqual(online.frames([1]), {1: self.jpg})
        self.assertEqual(cache.usage()[self.key]["counts"]["ASR 分段"], [1, 0])

    def test_sentence_cache_does_not_reuse_coarse_transcripts(self):
        folder = cache_dir(self.video)
        with patch("videomind.video.segments.ASR_VERSION", "older"):
            old = Segments(self.video, folder, 90, "fun-asr-realtime")
            (old.folder / "0.json").write_text('{"range":[0,90],"cues":[]}')
        current = Segments(self.video, folder, 90, "fun-asr-realtime")
        self.assertIsNone(current.cached(0))
        self.assertEqual(old.cached(0), ())
        for version in ("v1", "v2"):
            self.assertTrue(cache.managed("videos", f"cloud-{version}-fun-asr-realtime.srt"))

    def test_ttl_protects_recent_active_models_unknown_and_temp(self):
        cache.layout()
        model = cache.ROOT / "models" / "model.bin"
        model.write_bytes(b"model")
        old = time.time() - 45 * 86400
        dirs = [cache.folder("videos", c * 24) for c in "abcde"]
        for d in dirs:
            f = d / "embedded.srt"
            f.write_text("data")
            for item in (d, f):
                os.utime(item, (old, old))
        cache.record("b" * 24, "字幕", True)
        (dirs[4] / "user.txt").write_text("keep")
        with cache.lock("videos-" + "c" * 24), cache.temporary() as tmp:
            (Path(tmp) / "part.wav").write_bytes(b"temp")
            cache.report(clean=True, expired=True, apply=True, protected={"d" * 24}, days=30)
            self.assertTrue(Path(tmp).exists())
        self.assertEqual([p.exists() for p in dirs], [False, True, True, True, True])
        self.assertTrue(model.exists())
        self.assertTrue(self.video.exists())
        self.assertEqual(list((cache.ROOT / "temp").iterdir()), [])

    def test_video_cleanup_and_frame_reuse(self):
        extract = Mock(return_value=self.jpg)
        for _ in range(2):
            self.assertEqual(cache.local_frame(self.video, 1, extract), self.jpg)
        extract.assert_called_once()
        self.assertIn("50.0%", cache.report({self.key}))
        other = cache.folder("sources", "f" * 24) / "captions-auto.srt"
        other.write_text("keep")
        frame = cache.ROOT / "frames" / self.key / "frame-1000.jpg"
        cli = VideoMindCLI.__new__(VideoMindCLI)
        cli.chat = ChatService.__new__(ChatService)
        cli.chat.context = Mock()
        cli.chat.context.return_value.select.return_value = Mock(id=uuid4(), title="lesson")
        with (
            patch(
                "videomind.storage.repositories.VideoRepository.get",
                return_value=Mock(source=str(self.video), source_type="LOCAL"),
            ),
            patch("videomind.service.TaskRepository.active_cache_keys", return_value=set()),
        ):
            self.assertIn("预览", cli.command("/cache clean 1"))
            self.assertTrue(frame.exists())
            cli.command("/cache clean 1 --apply")
        self.assertFalse(frame.exists())
        self.assertTrue(other.exists())
        self.assertTrue(self.video.exists())

    def test_migration_conflict_keeps_both(self):
        cache.layout()
        current = cache_dir(self.video)
        old = cache.ROOT / self.key
        old.mkdir()
        (old / "embedded.srt").write_text("old")
        (current / "embedded.srt").write_text("new")
        cache.migrate()
        self.assertEqual((current / "embedded.srt").read_text(), "new")
        self.assertEqual((old / "embedded.srt").read_text(), "old")
        with self.assertRaises(ValueError):
            cache.report(clean=True, apply=True)
