from contextlib import chdir, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from videomind.core.agent import ask
from videomind.cli import main
from videomind.memory import media_key
from videomind.video.online import OnlineVideo, canonical_url, choose_track, download_error
from videomind.rag.retrieval import Retriever
from tests.test_evidence import request
from tests.test_review import CUES, GOOD, ROOT, scripted


SHORT = "https://youtu.be/abcdefghijk?si=abc"
FULL = "https://www.youtube.com/watch?v=abcdefghijk"


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_identity(self):
        first = OnlineVideo(SHORT)
        second = OnlineVideo(FULL + "&t=4&list=x")
        self.assertEqual(media_key(first, CUES), media_key(second, CUES))
        self.assertEqual(canonical_url("https://youtube.com/shorts/abcdefghijk"), FULL)
        self.assertEqual(first.link(3.7), FULL + "&t=3")
        self.assertNotEqual(OnlineVideo("https://bilibili.com/video/BV123?p=2").folder,
                            OnlineVideo("https://bilibili.com/video/BV123?p=1").folder)
        for bad in ["file:///tmp/video", "https://youtube.com/playlist?list=abc",
                    "https://user:pwd@example.org/v"]:
            with self.assertRaises(ValueError):
                OnlineVideo(bad)

    def test_language_and_errors(self):
        info = {"subtitles": {"live_chat": [1], "en": [1]},
                "automatic_captions": {"fr": [1], "zh-Hans-orig": [1]}}
        self.assertEqual(choose_track(info, "auto"), ("zh-Hans-orig", True))
        self.assertEqual(choose_track(info, "en"), ("en", False))
        self.assertIsNone(choose_track(info, "de"))
        self.assertIn("--cookies", download_error("Sign in to confirm you're not a bot"))

    def test_douyin_modal_identity_and_extractor(self):
        from yt_dlp.extractor.tiktok import DouyinIE

        target = "https://www.douyin.com/video/7721007001358742948"
        variants = [target, "https://www.douyin.com/jingxuan?modal_id=7721007001358742948",
                    "https://www.douyin.com/?recommend=1&modal_id=7721007001358742948"]
        for url in variants:
            self.assertEqual(canonical_url(url), target)
            self.assertEqual(OnlineVideo(url).folder, OnlineVideo(target).folder)
            self.assertTrue(DouyinIE.suitable(canonical_url(url)))
        with self.assertRaisesRegex(ValueError, "单条视频"):
            canonical_url("https://www.douyin.com/jingxuan")
        self.assertEqual(canonical_url("https://v.douyin.com/short/"), "https://v.douyin.com/short/")

    def test_platform_errors_are_not_confused(self):
        self.assertIn("HTTP 429", download_error("HTTP Error 429: Too Many Requests"))
        self.assertNotIn("429", download_error("unavailable video 77214291234"))
        self.assertIn("--cookies", download_error("Fresh cookies (not necessarily logged in) are needed"))

    def test_search_and_ask_links(self):
        with patch.object(OnlineVideo, "run", side_effect=AssertionError), \
                patch.object(sys, "argv", ["main.py", SHORT, "--srt", str(ROOT / "demo.srt"),
                                           "--retrieval", "keyword", "--search", "空值缓存"]), \
                redirect_stdout(StringIO()) as output:
            main()
        self.assertIn(FULL + "&t=3", output.getvalue())
        model = scripted(request("空值缓存"), GOOD)
        result = ask(model, CUES, "空值缓存多久", index=Retriever(CUES, "keyword"),
                     link=OnlineVideo(SHORT).link, include_evidence=True)
        self.assertIn(FULL + "&t=3", result)

    def test_caption_cache_and_refresh(self):
        src = OnlineVideo(SHORT)
        src.info = {"subtitles": {"zh": [1]}}
        def produce(work, key, auto):
            path = work / "test.srt"
            path.write_bytes((ROOT / "demo.srt").read_bytes())
            return path
        with patch.object(src, "captions", side_effect=produce) as caption:
            self.assertEqual(src.subtitles(None, "auto", "fun-asr-realtime")[0], CUES)
            self.assertEqual(OnlineVideo(FULL).subtitles(None, "auto", "fun-asr-realtime")[0], CUES)
            src.refresh = True
            src.subtitles(None, "auto", "fun-asr-realtime")
            self.assertEqual(caption.call_count, 2)

    def test_asr_fallback_only_keeps_srt(self):
        src = OnlineVideo(SHORT)
        src.info = {"formats": [{}]}

        def download(work, *args, **kwargs):
            self.assertIn("bestaudio/best", args)
            (work / "audio.mp4").write_bytes(b"audio")

        def transcribe(wav, output, model):
            output.write_bytes((ROOT / "demo.srt").read_bytes())

        with patch.object(src, "run", side_effect=download) as run, \
                patch("videomind.video.prepare.streams", return_value={"streams": [{"codec_type": "audio"}]}), \
                patch("videomind.video.prepare.convert", return_value=True), patch("videomind.video.prepare.transcribe", side_effect=transcribe):
            cues, path = src.subtitles(None, "auto", "fun-asr-realtime")
            self.assertEqual(cues, CUES)
            self.assertEqual(list(src.folder.iterdir()), [path])
            self.assertEqual(src.subtitles(None, "auto", "fun-asr-realtime")[0], CUES)
            self.assertEqual(run.call_count, 1)

    def test_blocked_page_does_not_download_audio(self):
        src = OnlineVideo(SHORT)
        response = type("Response", (), {"stdout": "{}", "stderr": "Sign in to confirm"})()
        with patch.object(src, "run", return_value=response) as run:
            with self.assertRaisesRegex(ValueError, "--cookies"):
                src.subtitles(None, "auto", "fun-asr-realtime")
            self.assertEqual(run.call_count, 1)

    def test_real_http_caption_and_frame(self):
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                requests.append(self.path)
                if self.path == "/lesson.vtt":
                    mime = "text/vtt"
                    data = b"WEBVTT\n\n00:00:03.000 --> 00:00:07.000\n60 seconds\n\n"
                elif self.path == "/demo.mp4":
                    mime = "video/mp4"
                    data = (ROOT / "demo.mp4").read_bytes()
                else:
                    mime = "text/html"
                    data = (b'<html><head><title>VideoMind</title></head><body>'
                            b'<video src="/demo.mp4"><track src="/lesson.vtt" kind="subtitles" '
                            b'srclang="en"></video></body></html>')
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/lesson"
                video = OnlineVideo(url)
                cues, _ = video.subtitles(None, "auto", "fun-asr-realtime")
                self.assertEqual(cues[0].text, "60 seconds")
                self.assertEqual(cues[0].start, 3)
                self.assertNotIn("/demo.mp4", requests)
                jpeg = video.frame(14)
                self.assertTrue(jpeg.startswith(b"\xff\xd8"))
                self.assertIn("/demo.mp4", requests)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(OnlineVideo(url).frame(14), jpeg)
        self.assertEqual(OnlineVideo(url).subtitles(None, "auto", "fun-asr-realtime")[0], cues)
