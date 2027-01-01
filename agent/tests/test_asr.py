import base64
import io
import json
import os
import time
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from videomind.config import asr_model
from videomind.storage import asr, cache
from videomind.video.media import read_srt
from videomind.video.segments import Segments
from videomind.video.transcription import (
    parse_response,
    request_block,
    timed_phrases,
    transcribe,
)
from videomind.workflow.worker import retry_delay


class SentenceTimingTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "sentence_id": 0, "sentence_end": True, "begin_time": 200, "end_time": 30096,
            "text": "开始。结束！",
            "words": [
                {"begin_time": 200, "end_time": 15800, "text": "开始", "punctuation": "。"},
                {"begin_time": 15920, "end_time": 30096, "text": "结束", "punctuation": "！"},
            ],
        }

    def test_real_mp3_tail_clips_only_last_word_for_json_and_sse(self):
        data = {"output": {"sentence": self.row}}
        for response in [httpx.Response(200, json=data), stream("data:" + json.dumps(data) + "\n\n")]:
            self.assertEqual(parse_response(response, 30), [(0.2, 15.8, "开始。"), (15.92, 30, "结束！")])

    def test_bad_word_alignment_keeps_original_interval_and_text(self):
        first, last = self.row["words"]
        for words in (
            [], [first], [first, dict(last, text="错")], [first, dict(last, begin_time=15700)],
            [first, dict(last, begin_time=30001)], [first, dict(last, end_time=30200)],
            [first, dict(last, begin_time=None)], [dict(first, end_time=30002), last],
        ):
            row = dict(self.row, words=words, end_time=30200)
            with self.subTest(words=words):
                self.assertEqual(timed_phrases(row, 0.2, 30, row["text"]), [(0.2, 30, row["text"])])

    def test_english_spaces_decimal_and_pause(self):
        text = "Use version 3.5. Run it now"
        words = [
            {"text": t, "begin_time": start, "end_time": start + 100}
            for t, start in zip(["Use", "version", "3.", "5.", "Run", "it", "now"],
                                [0, 200, 400, 600, 800, 1000, 2200], strict=True)
        ]
        self.assertEqual(timed_phrases({"words": words}, 0, 3, text),
                         [(0, .7, "Use version 3.5."), (.8, 1.1, "Run it"), (2.2, 2.3, "now")])

    def test_timed_space_does_not_collapse_sentence_boundaries(self):
        words = [
            {"text": text, "begin_time": i * 200, "end_time": (i + 1) * 200}
            for i, text in enumerate(["O", " ", "log", " ", "n。", "继续。"])
        ]
        text = "O log n。继续。"
        self.assertEqual(timed_phrases({"words": words}, 0, 1.2, text),
                         [(0, 1, "O log n。"), (1, 1.2, "继续。")])

    def test_multiple_padded_tokens_stay_in_the_final_caption(self):
        text = "开始。还剩多少呢？"
        words = [
            {"text": t, "begin_time": a, "end_time": b}
            for t, a, b in [("开始。", 200, 15000), ("还剩", 16000, 29976),
                            ("多", 29976, 30016), ("少", 30016, 30056), ("呢？", 30056, 30096)]
        ]
        row = dict(self.row, text=text, words=words)
        self.assertEqual(timed_phrases(row, .2, 30, text),
                         [(.2, 15, "开始。"), (16, 30, "还剩多少呢？")])
        for bad in [dict(words[-1], begin_time=30030), dict(words[-1], end_time=30160),
                    dict(words[-1], text="啊？")]:
            self.assertEqual(timed_phrases(dict(row, words=[*words[:-1], bad]), .2, 30, text),
                             [(.2, 30, text)])

    def test_short_sentence_stays_together_long_clause_uses_word_boundary(self):
        text = "打开门，进入。"
        words = [
            {"text": "打开门，", "begin_time": 10, "end_time": 5000},
            {"text": "进入。", "begin_time": 5100, "end_time": 8000},
        ]
        self.assertEqual(timed_phrases({"words": words}, 0, 8, text), [(0, 8, text)])
        words[1]["end_time"] = 12000
        self.assertEqual(timed_phrases({"words": words}, 0, 12, text),
                         [(.01, 5, "打开门，"), (5.1, 12, "进入。")])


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
        200,
        headers={"Content-Type": "text/event-stream;charset=utf-8"},
        content="".join(events).encode(),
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
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("videomind.storage.cache.ROOT", self.root))
        self.post = self.enterContext(patch("videomind.video.transcription.httpx.post"))
        self.sleep = self.enterContext(
            patch("videomind.video.transcription.time.sleep")
        )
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
        self.assertEqual(
            self.run_block(), [(0.04, 0.43, "第一句"), (0.52, 1, "第二句")]
        )
        call = self.post.call_args
        self.assertTrue(
            call.args[0].startswith("https://dashscope.aliyuncs.com/api/v1/")
        )
        self.assertEqual(call.kwargs["headers"]["X-DashScope-SSE"], "enable")
        data = call.kwargs["json"]
        self.assertEqual(data["model"], "fun-asr-realtime")
        audio = data["input"]["messages"][0]["content"][0]["audio"]
        self.assertTrue(audio.startswith("data:audio/wav;base64,"))
        with wave.open(io.BytesIO(base64.b64decode(audio.split(",")[1]))) as wav:
            self.assertEqual(wav.readframes(16000), self.pcm)

    def test_short_wav_retries_as_mp3_once(self):
        self.post.side_effect = [
            httpx.Response(400),
            stream(event(1, 20, 1400, "尾段")),
        ]
        self.assertEqual(self.run_block(), [(0.02, 1, "尾段")])
        self.assertEqual(
            [
                c.kwargs["json"]["parameters"]["format"]
                for c in self.post.call_args_list
            ],
            ["wav", "mp3"],
        )
        self.pcm = self.pcm * 2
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
            self.post.call_args.args[0].startswith(
                "https://ws-test.cn-beijing.maas.aliyuncs.com/"
            )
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
            for bad in [
                stream(),
                stream(event(1, 0, 300, "一"), event(2, 400, None, "二", False)),
                stream(event(1, 500, 450, "坏时间")),
                stream('data:{"code":"error"}\n\n'),
            ]:
                self.post.return_value = bad
                segments = Segments(source, Path(tmp), 1, asr_model() + str(id(bad)))
                with self.assertRaises(ValueError):
                    segments.transcribe(0)
                self.assertIsNone(segments.cached(0))

    def test_audio_review_requires_explicit_silence(self):
        from videomind.video.vad import no_speech

        for value in ("SILENT", "VOICE", "uncertain"):
            data = {"output":{"choices":[{"message":{"content":[{"text": value}]}}]}}
            self.post.return_value = httpx.Response(200, json=data, request=httpx.Request("POST","https://example.org"))
            self.assertEqual(no_speech(self.pcm, 16000), value=="SILENT")
        self.post.side_effect = httpx.ReadTimeout("timeout")
        self.assertFalse(no_speech(self.pcm, 16000))

    def test_only_digital_silence_skips_cloud_vad(self):
        with TemporaryDirectory() as tmp, patch(
            "videomind.video.segments.request_block", return_value=[(0, 1, "讲话")]
        ) as request:
            stream = Segments(Path("video.mp4"), Path(tmp), 60, asr_model())
            self.assertEqual(stream._block(0, 0, bytes(960000), 16000), [])
            self.assertEqual(stream._block(0, 480000, self.pcm * 30, 16000), [(0, 1, "讲话")])
            request.assert_called_once()

    def test_empty_400_requires_independent_vad(self):
        from videomind.video.transcription import AudioRejected

        self.post.return_value = httpx.Response(
            400, json={}, headers={"x-request-id": "empty-1"}
        )
        with patch("videomind.video.transcription.no_speech", return_value=True):
            self.assertEqual(self.run_block(), [])
        self.pcm *= 2
        with (
            patch("videomind.video.transcription.no_speech", return_value=False),
            self.assertRaisesRegex(AudioRejected, "empty-1"),
        ):
            self.run_block()

    def test_diagnostics_are_redacted_and_config_errors_stop(self):
        from videomind.video.media import InvalidMedia

        self.post.return_value = httpx.Response(
            400,
            json={
                "code": "InvalidModel",
                "request_id": "rid-test",
                "message": "unknown model fake-test-key data:audio/mp3;base64,secret",
            },
        )
        with self.assertRaises(InvalidMedia) as caught:
            self.run_block()
        message = str(caught.exception)
        self.assertIn("InvalidModel", message)
        self.assertIn("rid-test", message)
        self.assertNotIn("fake-test-key", message)
        self.assertNotIn("secret", message)
        self.post.assert_called_once()

    def test_rejected_audio_becomes_missing_segment_on_compensation(self):
        from videomind.video.transcription import AudioRejected, BlockError

        with TemporaryDirectory() as tmp, patch(
            "videomind.video.segments.request_block",
            side_effect=AudioRejected("HTTP 400 request_id=sample"),
        ):
            source = Path(tmp) / "input.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(self.pcm * 30)
            segments = Segments(source, Path(tmp), 30, asr_model())
            with self.assertRaises(BlockError):
                segments.transcribe(0)
            self.assertIsNone(segments.cached(0))
            rows = segments.transcribe(0, compensate=True)
            self.assertEqual(rows, ())
            self.assertEqual(segments.cached(0), ())
            restored = Segments(source, Path(tmp), 30, asr_model())
            self.assertEqual(restored.cached(0), ())
            self.assertEqual(restored.missing_audio[0], [[i, i+5000] for i in range(0,30000,5000)])

    def test_checkpoint_resume_recovers_only_rejected_interval(self):
        from videomind.video.transcription import AudioRejected, BlockError

        calls = []

        def request(pcm, rate, model, *, folder):
            seconds = len(pcm) // (2 * rate)
            calls.append(seconds)
            if len(calls) in (2, 4):
                raise AudioRejected("HTTP 400 request_id=sample")
            return [(0.1, 0.9, "测试")]

        with (
            TemporaryDirectory() as tmp,
            patch("videomind.video.segments.request_block", side_effect=request),
        ):
            source = Path(tmp) / "input.wav"
            with wave.open(str(source), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(self.pcm * 90)
            segments = Segments(source, Path(tmp), 90, asr_model())
            with self.assertRaisesRegex(BlockError, "00:00:40.000"):
                segments.transcribe(0)
            self.assertIsNone(segments.cached(0))
            self.assertEqual(calls, [30, 30, 10, 10, 10, 30])
            rows = segments.transcribe(0, compensate=True)
            self.assertEqual(calls[6:], [5, 5])
            self.assertEqual(
                [r.start for r in rows], [0.1, 30.1, 40.1, 45.1, 50.1, 60.1]
            )
            self.assertEqual(rows, segments.cached(0))
            self.assertFalse(list(segments.folder.glob("block-*.json")))

    def test_network_retry_and_word_timing(self):
        row = {
            "sentence_id": 1,
            "text": "你好。再见。",
            "begin_time": 0,
            "end_time": 980,
            "sentence_end": True,
            "words": [
                {
                    "text": "你好",
                    "punctuation": "。",
                    "begin_time": 20,
                    "end_time": 400,
                },
                {
                    "text": "再见",
                    "punctuation": "。",
                    "begin_time": 500,
                    "end_time": 980,
                },
            ],
        }
        self.post.side_effect = [
            httpx.ConnectError("unreachable"),
            httpx.Response(200, json={"output": {"sentence": row}}),
        ]
        self.assertEqual(
            self.run_block(), [(0.02, 0.4, "你好。"), (0.5, 0.98, "再见。")]
        )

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
                wav.writeframes(self.pcm * 30 + b"\x02\x00" * 480000 + self.pcm)
            out = path.with_suffix(".srt")
            transcribe(path, out, asr_model())
            self.assertEqual(
                [(c.start, c.end) for c in read_srt(out)],
                [(0.1, 0.9), (30.2, 30.8), (60.3, 60.9)],
            )
            self.assertEqual(self.post.call_count, 5)
            self.assertEqual(self.sleep.call_count, 2)

    def test_shared_content_lock_and_last_source_cleanup(self):
        self.post.return_value = stream(event(1, 0, 800, "相同音频"))
        folders = [cache.folder(kind, str(i) * 24) for i, kind in enumerate(["videos", "sources"] * 4)]

        def run(folder):
            return request_block(self.pcm, 16000, asr_model(), folder=folder)

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(run, folders)), [[(0, .8, "相同音频")]] * 8)
        self.post.assert_called_once()
        cache.purge_keys({f.name for f in folders[:-1]})
        self.assertEqual(run(folders[-1]), [(0, .8, "相同音频")])
        self.post.assert_called_once()
        cache.purge_keys({folders[-1].name})
        self.assertFalse(list(self.root.glob("*/*/asr-*.json")))
        self.assertNotIn("相同音频", (self.root / "asr-usage.json").read_text(encoding="utf8"))

    def test_resegment_and_duration_drift_use_final_words(self):
        row = {"sentence_id": 1, "begin_time": 0, "end_time": 900, "text": "甲。乙", "sentence_end": True,
                   "words": [{"begin_time": 0, "end_time": 300, "text": "甲。"}, {"begin_time": 500, "end_time": 900, "text": "乙"}]}
        self.post.return_value = httpx.Response(200, json={"output": {"sentence": row}})
        source = self.root / "input.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm)
        folder = cache.folder("videos", "a" * 24)
        old = Segments(source, folder, 1, asr_model())
        with patch("videomind.video.transcription.timed_phrases", return_value=[(0, .9, "甲。乙")]):
            self.assertEqual(len(old.transcribe(0)), 1)
        with patch("videomind.video.segments.ASR_VERSION", "next"):
            new = Segments(source, folder, 1.001, asr_model())
            self.assertIsNone(new.cached(0))
            self.assertEqual([c.start for c in new.transcribe(0)], [0, .5])
        self.post.assert_called_once()
        self.assertEqual(len(old.cached(0)), 1)
        self.assertNotIn("fake-test-key", next(folder.glob("asr-*.json")).read_text(encoding="utf8"))

    def test_timeout_blocks_worker_and_redelivery_until_cooldown(self):
        self.post.side_effect = [httpx.ReadTimeout("lost"), stream(event(1, 0, 800, "恢复"))]
        for _ in range(4):
            with self.assertRaises(asr.SubmissionStopped) as exc:
                self.run_block()
            self.assertIsNone(retry_delay(exc.exception, 1))
        self.post.assert_called_once()
        with patch("videomind.storage.asr.time.time", return_value=time.time() + 601):
            self.assertEqual(self.run_block(), [(0, .8, "恢复")])
        self.assertEqual(self.post.call_count, 2)

    def test_retry_budget_and_breaker_are_shared(self):
        self.post.return_value = httpx.Response(503)
        for generation in range(1, 5):
            with self.assertRaises(asr.SubmissionStopped) as exc:
                self.run_block()
            self.assertIsNone(retry_delay(exc.exception, generation))
        self.pcm *= 2
        with self.assertRaisesRegex(asr.SubmissionStopped, "连续异常"):
            self.run_block()
        self.assertEqual(self.post.call_count, 3)
        self.assertIn("短期重复提交 2 次", asr.report())
        self.assertIn("拦截 4 次", asr.report())

    def test_whole_audio_restart_does_not_replay_first_block(self):
        source = self.root / "source.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm * 30 + b"\x02\x00" * 480000 + self.pcm)
        ok = stream(event(1, 100, 900, "测试"))
        self.post.side_effect = [ok, httpx.ReadTimeout("lost"), ok, ok]
        out = source.with_suffix(".srt")
        folder = cache.folder("sources", "b" * 24)
        with self.assertRaises(asr.SubmissionStopped):
            transcribe(source, out, asr_model(), folder=folder)
        with patch("videomind.storage.asr.time.time", return_value=time.time() + 601):
            transcribe(source, out, asr_model(), folder=folder)
        self.assertEqual([c.start for c in read_srt(out)], [.1, 30.1, 60.1])
        self.assertEqual(self.post.call_count, 4)
        transcribe(source, out, asr_model(), folder=cache.folder("videos", "c" * 24))
        self.assertEqual(self.post.call_count, 4)
        self.assertIn("91.00 秒", asr.report())
        self.assertIn("原始句缓存命中 4 次", asr.report())

    def test_key_separates_model_workspace_pcm_and_caches_verified_silence(self):
        self.post.return_value = httpx.Response(400, json={})
        with patch("videomind.video.transcription.no_speech", return_value=True) as review:
            self.assertEqual(self.run_block(), [])
            self.assertEqual(self.run_block(), [])
            review.assert_called_once()
        self.post.return_value = stream(event(1, 0, 800, "测试"))
        request_block(self.pcm, 16000, "different")
        self.pcm = b"\x03\x00" * 16000
        self.run_block()
        os.environ["DASHSCOPE_WORKSPACE_ID"] = "another"
        self.run_block()
        self.assertEqual(self.post.call_count, 4)

    def test_interrupted_submission_and_gateway_timeout(self):
        self.post.side_effect = [KeyboardInterrupt(), httpx.Response(504)]
        with self.assertRaises(KeyboardInterrupt):
            self.run_block()
        with self.assertRaises(asr.SubmissionStopped):
            self.run_block()
        self.pcm *= 2
        with self.assertRaisesRegex(asr.SubmissionStopped, "504"):
            self.run_block()
        with self.assertRaises(asr.SubmissionStopped):
            self.run_block()
        self.assertEqual(self.post.call_count, 2)

    def test_corrupt_copy_recovers_without_reupload(self):
        self.post.return_value = stream(event(1, 0, 800, "真实文本"))
        one, two = [cache.folder("sources", c * 24) for c in "ab"]
        for folder in (one, two):
            request_block(self.pcm, 16000, asr_model(), folder=folder)
        path = next(one.glob("asr-*.json"))
        path.write_text(path.read_text(encoding="utf8").replace("真实文本", "错误文本"), encoding="utf8")
        rows = request_block(self.pcm, 16000, asr_model(), folder=one)
        self.assertEqual(rows, [(0, .8, "真实文本")])
        self.post.assert_called_once()

    def test_sixteen_bit_pcm_reused_across_whole_and_segmented_paths(self):
        self.post.return_value = stream(event(1, 0, 800, "模拟"))
        source = self.root / "input.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(self.pcm * 30 + bytes([2, 0]) * 480000 + self.pcm)
        transcribe(source, source.with_suffix(".srt"), asr_model(), folder=cache.folder("sources", "a" * 24))
        self.assertEqual(self.post.call_count, 3)
        for i, duration in enumerate((61, 61.001, 61)):
            with patch("videomind.video.segments.ASR_VERSION", f"version{i}"):
                parts = Segments(source, cache.folder("videos", str(i) * 24), duration, asr_model())
                self.assertEqual([cue.start for cue in parts.transcribe(0)], [0, 30, 60])
                self.assertEqual(self.post.call_count, 3)
        with patch.dict(os.environ, VIDEOMIND_ASR_PRICE_PER_SECOND="0.00033"):
            self.assertIn("¥0.0201", asr.report())

    def test_legacy_raw_index_and_no_rescan(self):
        import shutil

        source = cache.folder("videos", "a" * 24)
        target = cache.folder("sources", "b" * 24)
        self.post.return_value = stream(event(1, 0, 800, "旧缓存"))
        request_block(self.pcm, 16000, asr_model(), folder=source)
        shutil.rmtree(self.root / "asr-index")
        self.assertEqual(asr.rebuild_index(), 1)
        original = Path.iterdir

        def guarded(path):
            if path in (self.root / "videos", self.root / "sources"):
                raise AssertionError("不应再扫描视频根目录")
            return original(path)

        with patch.object(Path, "iterdir", guarded):
            self.assertEqual(request_block(self.pcm, 16000, asr_model(), folder=target), [(0, .8, "旧缓存")])
        self.post.assert_called_once()
        cache.purge_keys({source.name, target.name})
        self.assertFalse(list((self.root / "asr-index").glob("*/*/*")))
