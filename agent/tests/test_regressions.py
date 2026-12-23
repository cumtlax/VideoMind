from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from videomind.core.agent import ask
from videomind.video.captions import CaptionLinks
from videomind.video.online import OnlineVideo
from videomind.video.transcription import recognize
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_evidence import request
from tests.test_review import CUES, GOOD, PASS, ROOT, TTL, scripted


class RegressionTests(unittest.TestCase):
    def test_independent_caption_matches_video(self):
        parser = CaptionLinks("https://example.com/event/")
        parser.feed('<source src="/lesson.av1.webm"><source src="/lesson.mp4">'
                    '<a href="/other.vtt">other</a><a href="/lesson.vtt">captions</a>')
        self.assertEqual(parser.match("auto"), "https://example.com/lesson.vtt")
        self.assertIsNone(parser.match("zh"))
        parser.feed('<video src="/other.mp4">')
        self.assertIsNone(parser.match("auto"))

    def test_caption_before_media_download(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = OnlineVideo("https://example.com/lecture")
            video.info = {"extractor": "html5", "formats": [{}]}
            def caption(url, language, work):
                path = work / "captions.srt"
                path.write_bytes((ROOT / "demo.srt").read_bytes())
                return path
            with patch("videomind.video.online.page_caption", side_effect=caption), patch.object(video, "run") as run:
                self.assertEqual(video.subtitles(None, "auto", "tiny")[0], CUES)
                run.assert_not_called()

    def test_adjacent_frames_one_download(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            video = OnlineVideo("https://example.com/lecture")
            video.info = {"duration": 2000}
            def download(work, *args, **kwargs):
                self.assertIn("*1587.000-1592.000", args)
                (work / "clip.mp4").write_bytes(b"stub")
            with patch.object(video, "run", side_effect=download) as run, \
                    patch("videomind.video.online.extract", return_value=b"\xff\xd8image\xff\xd9") as extract:
                self.assertEqual(len(video.frames([1587, 1588, 1589, 1590])), 4)
                run.assert_called_once()
                self.assertEqual([c.args[1] for c in extract.call_args_list], [0, 1, 2, 3])
                self.assertEqual(len(video.frames([1587, 1588])), 2)
                self.assertEqual(run.call_count, 1)

    def test_empty_searches_get_final_answer(self):
        model = scripted(request("火星"), request("火星"), {"answer": "", "sources": []})
        index = Retriever(CUES, "keyword")
        index.search = Mock(wraps=index.search)
        self.assertIn("不足", ask(model, CUES, "火星", index=index))
        index.search.assert_called_once()
        self.assertEqual(model.invoke.call_count, 3)

    def test_rewriter_counts_and_is_used(self):
        index = Retriever(CUES, "keyword")
        index.english = True
        index.search = Mock(return_value=[CUES[1]])
        model = scripted(request("缓存时长"), "cache duration", GOOD)
        usage = Usage(limit=4)
        self.assertIn("60 秒", ask(MeteredModel(model, usage), CUES, "多久？", index=index))
        index.search.assert_called_once_with("cache duration", original="缓存时长")
        self.assertEqual(usage.calls, 3)

    def test_critic_keeps_supported_portion(self):
        reduced = dict(GOOD)
        model = scripted({"tasks": [TTL]}, dict(GOOD, answer="60 秒，所以永远不会再查数据库"),
                         {"passed": False, "supported_answer": reduced})
        answer = ask(model, CUES, "多久", strategy="deep", index=Retriever(CUES, "keyword"))
        self.assertIn("60 秒", answer)
        self.assertNotIn("永远不会", answer)
        self.assertEqual(model.invoke.call_count, 3)

    def test_critic_cannot_invent_source_in_reduced_answer(self):
        bad = dict(GOOD, sources=[{"id": "S9999", "quote": "不存在"}])
        model = scripted({"tasks": [TTL]}, GOOD,
                         {"passed": False, "supported_answer": bad}, GOOD, PASS)
        result = ask(model, CUES, "多久", strategy="deep", index=Retriever(CUES, "keyword"))
        self.assertNotIn("S9999", result)
        self.assertIn("60 秒", result)

    def test_low_confidence_segment_retried_without_repeating_other_blocks(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(np.zeros(2*16000, dtype="<i2").tobytes())
            def row(text, score):
                return iter([SimpleNamespace(start=0, end=2, text=text, avg_logprob=score,
                                              compression_ratio=1)]), None
            model = Mock()
            model.detect_language.return_value = ("en", .95, [])
            model.transcribe.side_effect = [row("very long wrong text " * 5, -2), row("correct", -.1)]
            with wave.open(str(path), "rb") as w:
                result = list(recognize(model, w, "en"))
            self.assertEqual(result, [(0, 2, "correct")])
            self.assertEqual(model.transcribe.call_count, 2)

    def test_chunk_offsets_and_consensus_language(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 16000, 0, "NONE", ""))
                w.writeframes(np.zeros(190*16000, dtype="<i2").tobytes())
            model = Mock()
            model.detect_language.return_value = ("en", .9, [])
            def transcribe(audio, **kwargs):
                self.assertEqual(kwargs["language"], "en")
                self.assertFalse(kwargs["condition_on_previous_text"])
                return iter([SimpleNamespace(start=0, end=len(audio)/16000, text="hello",
                                             avg_logprob=-.1, compression_ratio=1)]), None
            model.transcribe.side_effect = transcribe
            with wave.open(str(path), "rb") as w:
                rows = list(recognize(model, w))
            self.assertEqual([(a, b) for a, b, _ in rows], [(0,90), (90,180), (180,190)])
