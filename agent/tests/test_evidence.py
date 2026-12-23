import json
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
import numpy as np

from videomind.core.agent import ask
from videomind.core.evidence import render
from videomind.core.decision import video_task
from videomind.video.media import Cue
from videomind.rag.retrieval import Retriever
from videomind.core.claims import check_durations
from tests.test_review import CUES, GOOD, scripted


def request(query):
    return AIMessage(content="", tool_calls=[{
        "name": "search_video", "args": {"query": query}, "id": "lookup"
    }])


class EvidenceTests(unittest.TestCase):
    def test_original_is_verified_but_only_displayed_on_request(self):
        cues = [Cue("S400042", 438, 440, "我們會用前面講過的切分器")]
        draft = {"answer": "老師接著講解如何切分文檔。[S400042]",
                 "sources": [{"id": "S400042", "quote": cues[0].text}]}
        for question in ("最后一段字幕讲了什么？", "不用展示字幕原文", "请列出字幕原文"):
            answer = ask(scripted(request("切分器"), draft), cues, question,
                         decision=video_task(evidence=question == "请列出字幕原文"),
                         index=Retriever(cues, "keyword"), link=lambda t: f"https://example.org?t={t}")
            self.assertTrue(answer.startswith("老师接着讲解如何切分文档。"))
            for part in ("[S400042]", "https://", cues[0].text, "00:07:18"):
                self.assertEqual(part in answer, question == "请列出字幕原文")

    def test_no_implicit_evidence_override(self):
        model = scripted(request("缓存"), GOOD)
        self.assertNotIn("[S0002]", ask(model, CUES, "请给我字幕", decision=video_task(evidence=False)))

    def test_fast_retries_wrong_unit(self):
        model = scripted(request("空值缓存"), dict(GOOD, answer="60 分钟"), GOOD)
        answer = ask(model, CUES, "空值缓存多久？", index=Retriever(CUES, "keyword"))
        self.assertNotIn("分钟", answer)
        self.assertIn("60 秒", answer)
        self.assertEqual(model.invoke.call_count, 3)

    def test_swapped_durations(self):
        sources = [{"id": "S1", "quote": "锁过期时间为30秒"},
                   {"id": "S2", "quote": "空值缓存60秒"}]
        with self.assertRaises(ValueError):
            check_durations({"answer": "锁过期时间为60秒，空值缓存30秒", "sources": sources})

    def test_swapped_sources_with_matching_numbers(self):
        seen = {"S1": Cue("S1", 0, 1, "锁过期时间为30秒"),
                "S2": Cue("S2", 1, 2, "空值缓存60秒")}
        claims = [{"subject": "锁", "answer": "锁过期时间为60秒",
                   "sources": [{"id": "S2", "quote": "空值缓存60秒"}]},
                  {"subject": "空值缓存", "answer": "空值缓存30秒",
                   "sources": [{"id": "S1", "quote": "锁过期时间为30秒"}]}]
        with self.assertRaises(ValueError):
            render(json.dumps({"claims": claims}), seen)
        claims[0].update(subject="空值缓存", answer="空值缓存1分钟")
        claims[1].update(subject="锁", answer="锁过期时间为30秒")
        self.assertIn("空值缓存1分钟", render(json.dumps({"claims": claims}), seen))

    def test_bad_tool_id_is_not_replayed(self):
        bad = request("缓存")
        bad.tool_calls[0]["id"] = None
        model = scripted(bad, request("缓存"), GOOD)
        result = ask(model, CUES, "缓存多久", index=Retriever(CUES, "keyword"))
        self.assertIn("60 秒", result)
        self.assertNotIn(bad, model.invoke.call_args.args[0])

    def test_numeric_substrings(self):
        cue = Cue("S0002", 0, 2, "本例缓存 160 秒")
        data = dict(GOOD, sources=[{"id": cue.id, "quote": "60 秒"}])
        with self.assertRaises(ValueError):
            render(json.dumps(data), {cue.id: cue})

    def test_image_cannot_disable_subtitle_check(self):
        data = dict(GOOD, answer="60 分钟", sources=GOOD["sources"] + [{"id": "F1"}])
        with self.assertRaises(ValueError):
            render(json.dumps(data), {"S0002": CUES[1], "F1": 1.0})

    def test_long_hit_preserves_tail_and_next_candidate(self):
        cues = [Cue("S0002", 1, 2, "未展示的开头" + "前言"*3100 + "空值缓存 60 秒"),
                Cue("S0003", 2, 3, "其他缓存信息")]
        index = Retriever(cues, "keyword")
        model = scripted(request("空值缓存"), GOOD)
        result = ask(model, cues, "多久？", index=index, include_evidence=True)
        message = model.invoke.call_args.args[0][3].content
        self.assertIn("空值缓存 60 秒", message)
        self.assertIn("其他缓存信息", message)
        self.assertLessEqual(len(message), 6000)
        self.assertIn("00:00:01.000", result)

    def test_multiple_excerpts_from_one_cue(self):
        cues = [Cue("S0002", 0, 10, "缓存 60 秒" + "文本"*4000 + "锁 30 秒")]
        first = request("缓存")
        second = request("锁")
        second.tool_calls[0]["id"] = "other"
        claims = [{"subject": "缓存", "answer": "缓存 60 秒",
                   "sources": [{"id": "S0002", "quote": "缓存 60 秒"}]},
                  {"subject": "锁", "answer": "锁 30 秒",
                   "sources": [{"id": "S0002-2", "quote": "锁 30 秒"}]}]
        model = scripted(first, second, {"claims": claims})
        answer = ask(model, cues, "缓存和锁", index=Retriever(cues, "keyword"), include_evidence=True)
        self.assertIn("[S0002-2]", answer)

    def test_duration_object_with_particle(self):
        check_durations(GOOD, "空值的缓存留多久？请展示原文")
        with self.assertRaises(ValueError):
            check_durations(GOOD, "锁留多久？")

    def test_visual_fast_needs_pixels(self):
        model = scripted(request("空值缓存"), GOOD)
        result = ask(model, CUES, "画面中的锁过期时间是多少？", decision=video_task(visual=True), index=Retriever(CUES, "keyword"))
        self.assertIn("--vision", result)

    def test_semantic_hit_preserves_winning_chunk(self):
        cue = Cue("S0002", 1, 2, "前言"*4000 + "空值缓存 60 秒")
        with patch("videomind.rag.retrieval.Encoder") as encoder:
            def build(texts, refresh):
                return np.array([[float("空值缓存" in t)] for t in texts]), "test"
            encoder.return_value.index.side_effect = build
            encoder.return_value.encode.return_value = np.array([[1.]])
            with redirect_stdout(StringIO()) as log:
                index = Retriever([cue], "hybrid", trace=True)
                model = scripted(request("不存在的商品保留多久"), GOOD)
                ask(model, [cue], "多久？", index=index)
            self.assertIn("RRF", log.getvalue())
            self.assertIn("空值缓存 60 秒", model.invoke.call_args.args[0][3].content)
