import base64
import io
import json
import os
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from videomind.config import asr_model
from videomind.video.media import read_srt
from videomind.video.segments import Segments
from videomind.video.transcription import request_block, transcribe


def event(i, start, end, text, final=True):
    return (
        "data:"
        + json.dumps(
            {
                "output": {
                    "sentence": {
                        "sentence_id": i,
                        "begin_time": start,
                        "end_time": end,
                        "text": text,
                        "sentence_end": final,
                    }
                }
            },
            ensure_ascii=False,
        )
        + "\n\n"
    )


def stream(*events):
    return httpx.Response(
        200, headers={"Content-Type": "text/event-stream;charset=utf-8"}, content="".join(events).encode()
    )


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                DASHSCOPE_API_KEY="fake-test-key",
                DASHSCOPE_WORKSPACE_ID="",
                ASR_MODEL="fun-asr-realtime",
            )
        )
        self.post = self.enterContext(patch("videomind.video.transcription.httpx.post"))
        self.sleep = self.enterContext(patch("videomind.video.transcription.time.sleep"))
        self.pcm = b"\x01\x00" * 16000

    def run_block(self):
        return request_block(self.pcm, 16000, asr_model())

    def test_inline_audio_final_sentences_and_duplicates(self):
        self.post.return_value = stream(
            event(1, 0, None, "草稿", False),
            event(1, 40, 430, "第一句"),
            event(1, 40, 430, "第一句"),
            event(2, 520, 1020, "第二句"),
        )
        self.assertEqual(self.run_block(), [(0.04, 0.43, "第一句"), (0.52, 1, "第二句")])
        call = self.post.call_args
        self.assertTrue(call.args[0].startswith("https://dashscope.aliyuncs.com/api/v1/"))
        self.assertEqual(call.kwargs["headers"]["X-DashScope-SSE"], "enable")
        data = call.kwargs["json"]
        self.assertEqual(data["model"], "fun-asr-realtime")
        audio = data["input"]["messages"][0]["content"][0]["audio"]
        self.assertTrue(audio.startswith("data:audio/wav;base64,"))
        with wave.open(io.BytesIO(base64.b64decode(audio.split(",")[1]))) as wav:
            self.assertEqual(wav.readframes(16000), self.pcm)

    def test_short_wav_retries_as_mp3_once(self):
        self.post.side_effect = [httpx.Response(400), stream(event(1, 20, 1400, "尾段"))]
        self.assertEqual(self.run_block(), [(0.02, 1, "尾段")])
        self.assertEqual(
            [c.kwargs["json"]["parameters"]["format"] for c in self.post.call_args_list], ["wav", "mp3"]
        )
        self.post.side_effect = [httpx.Response(400), httpx.Response(400)]
        with self.assertRaisesRegex(ValueError, "400"):
            self.run_block()

    def test_auth_failure_and_endpoint(self):
        os.environ["DASHSCOPE_WORKSPACE_ID"] = "ws-test"
        self.post.return_value = httpx.Response(401, text="fake-test-key")
        with self.assertRaisesRegex(ValueError, "401") as error:
            self.run_block()
        self.assertNotIn("fake-test-key", str(error.exception))
        self.assertTrue(
            self.post.call_args.args[0].startswith("https://ws-test.cn-beijing.maas.aliyuncs.com/")
        )
        self.post.assert_called_once()

    def test_no_key_or_silence(self):
        os.environ["DASHSCOPE_API_KEY"] = ""
        self.assertEqual(request_block(bytes(32000), 16000, asr_model()), [])
        with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
            self.run_block()
        self.post.assert_not_called()

    def test_incomplete_audio_never_cached(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(self.pcm)
            segments = Segments(source, Path(tmp), 1, asr_model())
            for bad in [
                stream(),
                stream(event(1, 0, 300, "一"), event(2, 400, None, "二", False)),
                stream(event(1, 500, 450, "坏时间")),
                stream('data:{"code":"error"}\n\n'),
            ]:
                self.post.return_value = bad
                with self.assertRaises(ValueError):
                    segments.transcribe(0)
                self.assertIsNone(segments.cached(0))

    def test_network_retry_and_word_timing(self):
        row = {
            "sentence_id": 1,
            "text": "你好。再见。",
            "begin_time": 0,
            "end_time": 980,
            "sentence_end": True,
            "words": [
                {"text": "你好", "punctuation": "。", "begin_time": 20, "end_time": 400},
                {"text": "再见", "punctuation": "。", "begin_time": 500, "end_time": 980},
            ],
        }
        self.post.side_effect = [
            httpx.RemoteProtocolError("closed"),
            httpx.Response(200, json={"output": {"sentence": row}}),
        ]
        self.assertEqual(self.run_block(), [(0.02, 0.4, "你好。"), (0.5, 0.98, "再见。")])

    def test_full_audio_offsets_and_retry(self):
        self.post.side_effect = [
            httpx.Response(429),
            stream(event(1, 100, 900, "开头")),
            httpx.Response(503),
            stream(event(1, 200, 800, "中间")),
            stream(event(1, 300, 900, "末尾")),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "whole.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(self.pcm * 61)
            out = path.with_suffix(".srt")
            transcribe(path, out, asr_model())
            self.assertEqual(
                [(c.start, c.end) for c in read_srt(out)], [(0.1, 0.9), (30.2, 30.8), (60.3, 60.9)]
            )
            self.assertEqual(self.post.call_count, 5)
            self.assertEqual(self.sleep.call_count, 2)
