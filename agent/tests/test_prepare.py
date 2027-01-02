import subprocess
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from videomind.storage import cache
from videomind.video.media import Cue, Cues
from videomind.video.online import OnlineVideo
from videomind.video.prepare import subtitles
from videomind.workflow.media import MediaProcessor, sidecar

ROOT = Path(__file__).resolve().parent / "fixtures"


class PrepareTests(unittest.TestCase):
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
            self.assertEqual(MediaProcessor().subtitles(video)[0].text, "替换")

    def test_asr_cache_and_no_audio(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("sample.mp4")
            video.write_bytes((ROOT / "demo.mp4").read_bytes())
            with self.assertRaisesRegex(ValueError, "音轨"):
                subtitles(video)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / "demo.mp4"),
                            "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "copy",
                            "-c:a", "aac", str(video)], check=True)

            def fake(audio, output, name, *, folder, check=None):
                self.assertTrue(folder.is_dir())
                self.assertGreater(audio.stat().st_size, 1000)
                output.write_bytes((ROOT / "demo.srt").read_bytes())

            def partial(*args, **kwargs):
                fake(*args, **kwargs)
                return [(0, 0.25)]

            with patch("videomind.video.prepare.transcribe", side_effect=partial):
                cues, path = subtitles(video)
                self.assertIsNone(path)
                self.assertEqual(cues.gaps, [(0, 0.25)])
            with patch("videomind.video.prepare.transcribe", side_effect=fake) as asr:
                self.assertEqual(subtitles(video), subtitles(video))
                self.assertEqual(asr.call_count, 1)
                subtitles(video, refresh=True)
                subtitles(video, model_name="fun-asr-realtime-2026-02-28")
                self.assertEqual(asr.call_count, 3)

    def test_silent_transcription_returns_empty_cues_and_caches(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("silent.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / "demo.mp4"),
                            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1",
                            "-c:v", "copy", "-c:a", "aac", str(video)], check=True)

            def silent(audio, output, name, *, folder, check=None):
                output.write_text("", encoding="utf8")

            with patch("videomind.video.prepare.transcribe", side_effect=silent) as asr:
                cues, path = subtitles(video)
                self.assertEqual(list(cues), [])
                self.assertTrue(cues.asr)
                again, cached = subtitles(video)
                self.assertEqual(list(again), [])
                self.assertEqual(cached, path)
                self.assertEqual(asr.call_count, 1)

    def test_empty_sidecar_falls_back_to_transcription(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("clip.mp4")
            video.write_bytes(b"video")
            video.with_suffix(".srt").write_text("", encoding="utf8")
            fallback = Cues([Cue("S0001", 0, 1, "来自转写")], asr=True)
            with patch("videomind.workflow.media.subtitles", return_value=(fallback, None)) as sub:
                cues = MediaProcessor().subtitles(video)
            self.assertEqual(cues[0].text, "来自转写")
            self.assertTrue(cues.asr)
            sub.assert_called_once()

    def test_empty_explicit_srt_is_rejected(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            empty = Path("empty.srt")
            empty.write_text("", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "字幕为空"):
                MediaProcessor().subtitles(Path("clip.mp4"), explicit=empty)

    def test_empty_embedded_subtitle_falls_back_to_asr(self):
        from videomind.video.media import read_srt as real_read_srt

        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("v.mp4")
            video.write_bytes(b"video")
            root = Path(tmp) / "cache"

            def fake_convert(v, args, output):
                if "-c:s" in args:
                    output.write_text("", encoding="utf8")
                return True

            def fake_read(path):
                if not Path(path).read_text(encoding="utf-8-sig").strip():
                    return []
                return real_read_srt(path)

            def fake_transcribe(audio, output, name, *, folder, check=None):
                output.write_text("1\n00:00:00,000 --> 00:00:01,000\n语音\n", encoding="utf8")

            with (
                patch("videomind.video.prepare.streams",
                      return_value={"streams": [{"codec_type": "subtitle", "index": 0},
                                                {"codec_type": "audio", "index": 1}]}),
                patch("videomind.video.prepare.cache_dir", return_value=root),
                patch.object(cache, "ROOT", root),
                patch("videomind.video.prepare.convert", side_effect=fake_convert),
                patch("videomind.video.prepare.read_srt", side_effect=fake_read),
                patch("videomind.video.prepare.transcribe", side_effect=fake_transcribe),
            ):
                cues, _ = subtitles(video)
            self.assertTrue(cues.asr)
            self.assertEqual(cues[0].text, "语音")

    def test_online_empty_caption_cache_does_not_block_speech(self):
        with TemporaryDirectory() as tmp, patch.object(cache, "ROOT", Path(tmp) / "cache"):
            online = OnlineVideo("https://www.bilibili.com/video/BV1xG4y1F7nC")
            (online.folder / "captions-auto.srt").write_text("", encoding="utf8")
            speech = online.folder / "cloud-v3-auto-mock.srt"
            speech.write_text("1\n00:00:00,000 --> 00:00:01,000\n语音\n", encoding="utf8")
            cues, path = online.subtitles(None, "auto", "mock")
            self.assertEqual(cues[0].text, "语音")
            self.assertTrue(cues.asr)
            self.assertEqual(path, speech)

    def test_empty_sidecar_falls_back_to_real_transcribe_flow(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("sample.mp4")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(ROOT / "demo.mp4"),
                            "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "copy",
                            "-c:a", "aac", str(video)], check=True)
            video.with_suffix(".srt").write_text("", encoding="utf8")

            def fake_transcribe(audio, output, name, *, folder, check=None):
                output.write_text("1\n00:00:00,000 --> 00:00:01,000\n来自转写\n", encoding="utf8")

            with patch("videomind.video.prepare.transcribe", side_effect=fake_transcribe) as asr:
                cues = MediaProcessor().subtitles(video)
            self.assertEqual(asr.call_count, 1)
            self.assertEqual(cues[0].text, "来自转写")
            self.assertTrue(cues.asr)

    def test_empty_sidecars_try_remaining_tracks_before_asr(self):
        with TemporaryDirectory() as tmp, patch.object(cache, "ROOT", Path(tmp) / "cache"):
            video = Path(tmp) / "clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / "demo.mp4"),
                            "-f", "lavfi", "-i", "sine=duration=1", "-c:v", "copy",
                            "-c:a", "aac", str(video)], check=True)
            prefix = "1\n00:00:00,000 --> 00:00:01,000\n"
            tracks = [video.with_suffix(ext) for ext in (".srt", ".zh-Hans.srt", ".zh.txt", ".en.srt")]
            for track in tracks:
                track.write_text(prefix + track.name, encoding="utf8")
            with patch("videomind.video.prepare.transcribe", side_effect=AssertionError("不应转写")):
                for track in tracks:
                    with self.subTest(track=track.name):
                        self.assertEqual(sidecar(video), track)
                        self.assertEqual(MediaProcessor().subtitles(video)[0].text, track.name)
                    track.write_text("\ufeff \n\t", encoding="utf8")
            self.assertIsNone(sidecar(video))

    def test_empty_same_name_tries_sibling_subtitles_folder(self):
        with TemporaryDirectory() as tmp:
            video = Path(tmp) / "video" / "clip.mp4"
            video.parent.mkdir()
            video.with_suffix(".srt").touch()
            other = Path(tmp) / "subtitles" / "clip.srt"
            other.parent.mkdir()
            other.write_text("1\n00:00:00,000 --> 00:00:01,000\n旁挂字幕\n", encoding="utf8")
            self.assertEqual(sidecar(video), other)
            self.assertEqual(MediaProcessor().subtitles(video)[0].text, "旁挂字幕")

    def test_empty_embedded_cache_does_not_block_speech_cache(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = Path("clip.mp4")
            video.write_bytes(b"video")
            root = Path(tmp) / "cache"
            with (
                patch("videomind.video.prepare.cache_dir", return_value=root),
                patch("videomind.video.prepare.asr_model", return_value="mock"),
                patch.object(cache, "ROOT", root),
            ):
                root.mkdir(parents=True, exist_ok=True)
                (root / "embedded.srt").write_text("", encoding="utf8")
                speech = root / "cloud-v3-mock.srt"
                speech.write_text("1\n00:00:00,000 --> 00:00:01,000\n语音\n", encoding="utf8")
                cues, path = subtitles(video)
            self.assertEqual(path, speech)
            self.assertTrue(cues.asr)
            self.assertEqual(cues[0].text, "语音")

    def test_online_explicit_empty_srt_is_rejected(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            empty = Path("empty.srt")
            empty.write_text("", encoding="utf8")
            online = OnlineVideo("https://www.bilibili.com/video/BV1xG4y1F7nC")
            with self.assertRaisesRegex(ValueError, "字幕为空"):
                online.subtitles(empty, "auto", "mock")
