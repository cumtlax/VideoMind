from contextlib import chdir, closing, redirect_stdout
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

import numpy as np

from videomind.core.agent import ask
from videomind.cli import main
from videomind.rag.embedding import Encoder
from videomind.video.media import Cue, read_srt
from videomind.memory import Memory
from videomind.video.online import OnlineVideo
from videomind.video.prepare import subtitles
from videomind.rag.retrieval import Retriever
from videomind.video.segments import Segments
from videomind.storage.transcripts import TranscriptStore
from videomind.video.timeline import Timeline, question_range, time_range
from tests.test_agent_tools import calls
from tests.test_review import CUES, GOOD, ROOT, scripted


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def source(self, duration=205):
        return Segments(Path("lesson.webm"), Path("."), duration, "tiny", "en")

    def test_postgres_restores_partial_and_silent_parts(self):
        source = self.source()
        store = TranscriptStore(source.identity, "lecture", "local", source.duration, source.count)
        first = (Cue("S0001", 0, 1, "前言"),)
        last = (Cue("S200001", 181, 182, "结尾"),)
        store.save(0, first)
        store.save(0, first)
        store.save(1, ())
        self.assertEqual(store.read([0, 1, 2]), {0: first, 1: ()})
        with closing(Timeline(source, "keyword")) as timeline, \
                patch.object(source, "transcribe", return_value=last) as transcribe:
            timeline.store = store
            timeline.resume()
            self.assertFalse(timeline.complete)
            timeline.background()
            timeline.worker.join(8)
            self.assertTrue(timeline.complete, timeline.error)
            transcribe.assert_called_once_with(2, False)
        with closing(Timeline(source, "keyword")) as restored, \
                patch.object(source, "transcribe", side_effect=AssertionError):
            restored.store = store
            self.assertEqual(restored.load((180, 195)).cues, last)
            self.assertEqual(restored.current.numbers, (2,))
            self.assertEqual(restored.load().cues, first + last)

    def audio(self, duration):
        path = Path("audio.wav")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        f"sine=frequency=440:duration={duration}:sample_rate=16000", str(path)], check=True)
        return path

    def test_real_seek_silence_tail_and_resume(self):
        path = self.audio(185)
        source, _ = subtitles(path, incremental=True)
        sizes = []
        def decode(model, wav, language, trace, origin):
            sizes.append(wav.getnframes() / wav.getframerate())
            return [] if len(sizes) == 2 else [(0.1, 99, "  关键   内容  ")]
        with patch("videomind.video.segments.speech_model") as factory, \
                patch("videomind.video.segments.recognize", side_effect=decode):
            tail = source.transcribe(2)
            self.assertFalse((source.folder / "complete.srt").exists())
            self.assertEqual((tail[0].start, tail[0].end), (180.1, 185))
            self.assertEqual(source.transcribe(1), ())
            source.transcribe(0)
            self.assertEqual(sizes, [5, 90, 90])
            factory.assert_called_once()
        self.assertFalse(list(source.folder.rglob("*.wav")))
        restarted, _ = subtitles(path, incremental=True)
        with patch.object(restarted, "transcribe", side_effect=AssertionError):
            timeline = Timeline(restarted, "keyword")
            timeline.resume()
            rows = timeline.load().cues
            self.assertTrue(timeline.complete)
            self.assertEqual(rows[-1], tail[0])
            self.assertEqual(len({c.id for c in rows}), 2)
            self.assertEqual(restarted.cached(1), ())
            exported = read_srt(restarted.folder/"complete.srt")
            self.assertEqual([(c.start, c.end, c.text) for c in exported],
                             [(c.start, c.end, c.text) for c in rows])
        self.assertNotEqual(subtitles(path, incremental=True, language="en")[0].identity, source.identity)
        refreshed, _ = subtitles(path, incremental=True, refresh=True)
        self.assertNotEqual(source.identity, refreshed.identity)
        self.assertIsNone(refreshed.cached(0))

    def test_corrupt_or_wrong_range_is_not_complete(self):
        source = self.source()
        for bad in ["{", "null", '{"range":[1,90],"cues":[]}',
                    '{"range":[0,90],"cues":[{"id":"S0001","start":2,"end":91,"text":"坏"}]}']:
            (source.folder/"0.json").write_text(bad, encoding="utf8")
            self.assertIsNone(source.cached(0))

    def test_ready_while_worker_busy_and_stable_snapshot(self):
        source = self.source()
        started, proceed = Event(), Event()
        def transcribe(n, trace):
            if n == 1:
                started.set()
                if not proceed.wait(5):
                    raise ValueError("等待超时")
            return (Cue(f"S{n}", n*90, n*90+3, ["缓存", "锁", "索引"][n]),)
        with patch.object(source, "transcribe", side_effect=transcribe), closing(Timeline(source, "keyword")) as line:
            first = line.load(first=True)
            line.background()
            try:
                self.assertTrue(started.wait(3))
                self.assertIs(first, line.current)
                self.assertIn("1/3", line.status())
                self.assertEqual(first.index.search("缓存"), list(first.cues))
                self.assertEqual(first.index.search("索引"), [])
            finally:
                proceed.set()
            line.worker.join(5)
            self.assertTrue(line.complete)
            self.assertEqual(len(line.current.cues), 3)
            self.assertFalse(line.current.coverage)
            self.assertEqual(line.current.index.search("索引")[0].id, "S2")
            self.assertFalse(first.index.search("索引"))

    def test_failed_segment_does_not_discard_earlier_work(self):
        source = self.source(180)
        first = (Cue("S1", 1, 3, "缓存"),)
        last = (Cue("S2", 95, 99, "尾部"),)
        with patch.object(source, "transcribe", side_effect=[first, ValueError("中断"), last]) as work, \
                closing(Timeline(source, "keyword")) as line:
            line.load(first=True)
            line.background()
            line.worker.join(5)
            self.assertIn("中断", line.status())
            self.assertFalse(line.complete)
            self.assertEqual(line.current.cues, first)
            self.assertEqual(line.load().cues, first+last)
            self.assertEqual([c.args[0] for c in work.call_args_list], [0, 1, 1])

    def test_out_of_order_and_exact_range(self):
        source = self.source()
        def transcribe(n, trace):
            t = n*90
            return (Cue(f"S{n}0", t, t+2, "开头"), Cue(f"S{n}1", t+4, t+8, "结尾"))
        with patch.object(source, "transcribe", side_effect=transcribe) as work:
            line = Timeline(source, "keyword")
            self.assertNotIn("全片完成", line.status())
            view = line.load((94, 96))
            self.assertEqual([c.id for c in view.cues], ["S11"])
            self.assertEqual(view.index.search("开头"), [])
            line.load((92, 100))
            line.load((0, 90))
            final = line.load()
        self.assertEqual([c.args[0] for c in work.call_args_list], [1, 0, 2])
        self.assertEqual(list(final.cues), sorted(final.cues, key=lambda c: c.start))
        full = Retriever(final.cues, "keyword")
        for query in ("开头", "结尾"):
            self.assertEqual(final.index.search(query), full.search(query))
        self.assertEqual(final.index.postings, full.postings)

    def test_range_changes_reuse_encoder_for_existing_subtitles(self):
        with patch("videomind.rag.retrieval.Encoder") as factory:
            factory.return_value.incremental.side_effect = lambda texts, *args: (np.zeros((len(texts), 1)), 0)
            line = Timeline(CUES, "hybrid")
            initial = line.load((0, 3))
            self.assertIs(initial.index, line.load((1, 3)).index)
            second = line.load((3, 7))
            self.assertEqual(second.cues, (CUES[1],))
            factory.assert_called_once()

    def test_on_demand_does_not_start_transcription_before_selection(self):
        video = self.audio(100)
        with patch.object(sys, "argv", ["main.py", str(video), "--on-demand"]), \
                patch("builtins.input", side_effect=["/progress", "/exit"]), \
                patch("videomind.video.segments.speech_model", side_effect=AssertionError), \
                redirect_stdout(StringIO()) as out:
            main()
        self.assertIn("0/2", out.getvalue())
        self.assertNotIn("全片完成", out.getvalue())

    def test_incremental_embeddings_are_not_recomputed(self):
        encoder = Encoder.__new__(Encoder)
        def encode(texts):
            return np.ones((len(texts), 512), dtype=np.float32)
        with patch.object(encoder, "encode", side_effect=encode) as calls, \
                patch("videomind.rag.retrieval.Encoder", return_value=encoder):
            first = Retriever(CUES[:2], "hybrid", incremental=True, refresh=True)
            old_texts = set(first.vector_texts)
            new = Retriever(CUES, "hybrid", incremental=True, previous=first, refresh=True)
            self.assertFalse(old_texts.intersection(calls.call_args.args[0]))
            self.assertEqual(new.new_vectors, len(set(new.vector_texts) - old_texts))
            again = Retriever(CUES, "hybrid", incremental=True)
            self.assertEqual(again.new_vectors, 0)
            np.testing.assert_array_equal(again.matrix, new.matrix)
            self.assertEqual(calls.call_count, 2)

    def test_online_only_requests_intersecting_audio(self):
        src = OnlineVideo("https://example.org/lesson")
        src.info = {"formats":[{}], "duration": 800}
        audio = self.audio(90)
        def serve(work, *args, **kwargs):
            self.assertIn("--download-sections", args)
            self.assertIn("*540.000-630.000", args)
            (work/"section.wav").write_bytes(audio.read_bytes())
        with patch.object(src, "run", side_effect=serve) as download, \
                patch("videomind.video.segments.speech_model"), \
                patch("videomind.video.segments.recognize", return_value=[(62, 66, "示例")]):
            source, _ = src.subtitles(None, "auto", "tiny", incremental=True)
            download.assert_not_called()
            view = Timeline(source, "keyword").load((600, 610))
            self.assertEqual(view.cues[0].start, 602)
            self.assertFalse(list(src.folder.rglob("*.wav")))
            download.assert_called_once()

    def test_unknown_online_duration_never_downloads_full_audio_in_range_mode(self):
        src = OnlineVideo("https://example.org/lesson")
        src.info = {"formats":[{}]}
        with patch.object(src, "run", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "时长"):
            src.subtitles(None, "auto", "tiny", incremental="range")

    def test_real_http_direct_audio_probes_and_cuts_tail(self):
        # 用本机 HTTP 验证真实 yt-dlp + FFmpeg 管道，语音模型用可重现的替身。
        self.audio(95)
        class Handler(SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        def decode(model, wav, language, trace, origin):
            self.assertEqual(origin, 90)
            self.assertAlmostEqual(wav.getnframes()/16000, 5, delta=0.3)
            return [(0.2, 1, "末段")]

        with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(Path.cwd()))) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                src = OnlineVideo(f"http://127.0.0.1:{server.server_port}/audio.wav")
                source, _ = src.subtitles(None, "auto", "tiny", incremental="range")
                with patch("videomind.video.segments.speech_model"), patch("videomind.video.segments.recognize", side_effect=decode):
                    view = Timeline(source, "keyword").load((90, 94))
                self.assertEqual(view.cues[0].start, 90.2)
                self.assertIsNone(source.cached(0))
            finally:
                server.shutdown()
                thread.join()

    def test_partial_summary_does_not_replace_full_video_state(self):
        with closing(Memory(ROOT/"demo.srt", CUES)) as memory:
            memory.updates["summary"] = "已有完整摘要"
            memory.save("概括", "已有完整摘要")
            model = scripted(calls(("summarize_video", "概括")), GOOD, {"results":["R1"]})
            ask(model, CUES[:2], "概括视频内容", index=Retriever(CUES[:2], "keyword"),
                memory=memory, coverage="仅指定范围 0–7", region=(0,7))
            self.assertIn("仅指定范围", str(model.invoke.call_args_list[0]))
            memory.save("概括", "局部摘要")
            self.assertEqual(memory.study()["summary"], "已有完整摘要")

    def test_cli_commands_limit_scope_without_model(self):
        args = ["main.py", str(ROOT/"demo.srt"), "--on-demand", "--retrieval", "keyword"]
        with patch.object(sys, "argv", args), patch("videomind.config.model_from_env", side_effect=AssertionError), \
                patch("builtins.input", side_effect=["/range 0 3", "/chapters", "/range 3 7", "/all", "/exit"]), \
                redirect_stdout(StringIO()) as log:
            main()
        self.assertIn("章节编号需要完整时间轴", log.getvalue())
        self.assertIn("00:00:03.000–00:00:07.000", log.getvalue())
        with patch.object(sys, "argv", [*args, "--range", "3", "7", "--search", "缓存", "--with-context"]), \
                redirect_stdout(StringIO()) as log:
            main()
        self.assertIn("S0002", log.getvalue())
        self.assertNotIn("S0001", log.getvalue())

    def test_timestamp_formats(self):
        self.assertEqual(time_range(["1:02:03.5","63:04"]), (3723.5, 3784))
        self.assertEqual(question_range("第10分钟到第12分钟讲了什么"), (600,720))
        self.assertEqual(question_range("15:00–16:30 讲的是什么？"), (900,990))
        self.assertIsNone(question_range("空值缓存 60 秒有什么用"))
        for invalid in (["nan","4"], ["0","1:60"], ["0","0"], ["1","-3"]):
            with self.assertRaises(ValueError):
                time_range(invalid)
