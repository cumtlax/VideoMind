from contextlib import chdir
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from videomind.video.prepare import scene_times, subtitles

ROOT = Path(__file__).resolve().parents[2] / "examples"


class PrepareTests(unittest.TestCase):
    def test_scene_text_and_cache(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = ROOT / "demo.mp4"
            self.assertEqual(scene_times(video), [0, 12])
            with patch("videomind.video.prepare.scan", side_effect=AssertionError):
                self.assertEqual(scene_times(video), [0, 12])

    def test_embedded_and_external_priority(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("clip.mkv")
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / "demo.mp4"),
                            "-i", str(ROOT / "demo.srt"), "-map", "0:v", "-map", "1:s",
                            "-c", "copy", str(video)], check=True)
            cues, path = subtitles(video)
            self.assertEqual(path.name, "embedded.srt")
            self.assertIn("60 秒", cues[1].text)
            video.with_suffix(".srt").write_text("1\n00:00:00,000 --> 00:00:01,000\n替换", encoding="utf8")
            self.assertEqual(subtitles(video)[0][0].text, "替换")

    def test_asr_cache_and_no_audio(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("sample.mp4")
            video.write_bytes((ROOT / "demo.mp4").read_bytes())
            with self.assertRaisesRegex(ValueError, "音轨"):
                subtitles(video)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / "demo.mp4"),
                            "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "copy",
                            "-c:a", "aac", str(video)], check=True)

            def fake(audio, output, name):
                self.assertGreater(audio.stat().st_size, 1000)
                output.write_bytes((ROOT / "demo.srt").read_bytes())

            with patch("videomind.video.prepare.transcribe", side_effect=fake) as asr:
                self.assertEqual(subtitles(video), subtitles(video))
                self.assertEqual(asr.call_count, 1)
                subtitles(video, refresh=True)
                subtitles(video, model_name="fun-asr-realtime-2026-02-28")
                self.assertEqual(asr.call_count, 3)
