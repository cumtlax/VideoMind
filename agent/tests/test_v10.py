"""回归测试覆盖 v9 审查中可复现的错误，所有模型与平台交互均使用模拟回复。"""
from contextlib import chdir, closing, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from videomind.core.agent import ask
from videomind.core.evidence import render
from videomind.cli import main
from videomind.core.context import ContextBudget
from videomind.video.media import Cue
from videomind.memory import Memory
from videomind.video.online import OnlineVideo
from videomind.generation.overview import summarize
from videomind.rag.retrieval import Retriever
from videomind.core.decision import video_task
from videomind.core.runtime import MeteredModel, Usage
from tests.test_agent_tools import calls
from tests.test_evidence import request
from tests.test_review import CUES, FILTER, GOOD, PASS, ROOT, scripted


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.index = Retriever(CUES, "keyword")

    def test_wrong_subject_rejected_for_one_duration_and_bare_number(self):
        wrong = dict(GOOD, answer="视频中的锁过期时间为 60 秒")
        with self.assertRaises(ValueError):
            render(json.dumps(wrong), {"S0002": CUES[1]})
        for draft in [wrong, GOOD, dict(GOOD, answer="空值缓存60秒")]:
            model = scripted(request("空值缓存"), draft, {"sources": []})
            result = ask(model, CUES, "视频中的锁过期时间是多少？", index=self.index)
            self.assertNotIn("60", result)
        model = scripted(request("空值缓存"), dict(GOOD, answer="空值缓存1分钟"))
        self.assertIn("1分钟", ask(model, CUES, "空值缓存多久？", index=self.index))
        with self.assertRaises(ValueError):
            render(json.dumps(dict(wrong, answer="锁过期时间为 60 s")), {"S0002": CUES[1]})

    def test_local_question_and_negation_do_not_force_outputs(self):
        for q in ["概括视频中关于缓存穿透的那一段", "不要生成动画", "老师演示了什么？"]:
            self.assertFalse(video_task().required, q)

    def test_combination_keeps_requested_literal_quote(self):
        model = scripted(request("空值缓存"), calls(("summarize_video", "概括")), GOOD,
                         dict(GOOD, results=["R1"]))
        answer = ask(model, CUES, "概括视频内容，附空值缓存的原文", decision=video_task(summary=True, evidence=True), index=self.index)
        self.assertIn("关键时间点", answer)
        self.assertIn("[S0002]", answer)

    def test_rewording_does_not_spend_another_full_summary(self):
        model = scripted(calls(("summarize_video", "概括")), GOOD, calls(("summarize_video", "总结全片")),
                         {"results":["R1"]})
        answer = ask(model, CUES, "概括视频内容", index=self.index)
        self.assertIn("关键时间点", answer)
        self.assertEqual(model.invoke.call_count, 4)

    def test_cli_accepts_explicit_budget_above_22(self):
        argv = ["main.py", str(ROOT / "demo.srt"), "--max-calls", "48",
                "--retrieval", "keyword", "--ask", "空值缓存多久"]
        with patch("videomind.conversation.Conversation.decide", return_value=video_task()), patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out, \
                patch("videomind.config.model_from_env", return_value=scripted(request("空值缓存"), GOOD)):
            main()
        self.assertIn("60 秒", out.getvalue())

    def test_visual_question_cannot_finish_with_subtitle_summary(self):
        model = scripted(calls(("summarize_video", "概括")), GOOD, {"results": ["R1"]},
                         {"sources": []}, {"sources": []})
        answer = ask(model, CUES, "画面中的锁过期时间是多少？", video=ROOT / "demo.mp4", decision=video_task(visual=True), index=self.index)
        self.assertNotIn("60 秒", answer)
        self.assertNotIn("关键时间点", answer)

    def test_visual_combination_must_reference_real_frame(self):
        frame = AIMessage(content="", tool_calls=[{"id": "img", "name":"get_frames",
                                                  "args":{"timestamps":[14]}}])
        model = scripted(calls(("summarize_video", "概括全片")), GOOD, {"results":["R1"]},
                         frame, {"results":["R1"],"answer":"锁过期为30秒","sources":[{"id":"F1"}]})
        answer = ask(model, CUES, "概括视频，并说明画面中的锁过期时间", ROOT / "demo.mp4", decision=video_task(visual=True, summary=True), index=self.index, include_evidence=True)
        self.assertIn("[F1]", answer)
        self.assertIn("关键时间点", answer)

    def test_combined_request_recovers_omitted_demo(self):
        model = scripted(calls(("summarize_video", "概括")), GOOD, {"results": ["R1"]},
                         calls(("create_demo", "三数之和")), {"results": ["R1", "R2"]})
        result = ask(model, CUES, "概括视频内容，并生成三数之和的动态演示", decision=video_task(summary=True, demo=True), index=self.index)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())
        self.assertIn("关键时间点", result)

    def test_partial_selection_uses_existing_outputs_without_repeating_tools(self):
        model = scripted(calls(("summarize_video", "概括"), ("create_demo", "两数之和")), GOOD,
                         {"results": ["R2"]})
        result = ask(model, CUES, "概括视频并生成动态演示", decision=video_task(summary=True, demo=True), index=self.index)
        self.assertIn("关键时间点", result)
        self.assertIn(".html", result)
        self.assertEqual(model.invoke.call_count, 3)

    def test_restore_evidence_on_resume(self):
        task = {"question": "概括视频", "query": "缓存", "visual": False}
        model = scripted({"tasks": [task, FILTER]}, calls(("summarize_video", "概括")), GOOD,
                         {"results": ["R1"]})
        args = dict(job="resume", strategy="deep", index=self.index)
        with closing(Memory(ROOT / "demo.srt", CUES, Path.cwd().name)) as m:
            with self.assertRaisesRegex(ValueError, "模型请求上限"):
                ask(MeteredModel(model, Usage(4)), CUES, "分别介绍", memory=m, **args)
            expected = m.command("/evidence")
            self.assertIn("[S0002]", expected)
        with closing(Memory(ROOT / "demo.srt", CUES, Path.cwd().name)) as m:
            second = scripted({"answer":"布隆过滤器","sources":[{"id":"S0003","quote":"布隆过滤器"}]}, PASS)
            ask(second, CUES, "分别介绍", memory=m, **args)
            self.assertIn(expected, m.command("/evidence"))
            self.assertIn("[S0003]", m.answer_evidence)
            self.assertEqual(m.command("/evidence"), m.answer_evidence)

    def test_try_automatic_track_before_audio(self):
        source = OnlineVideo("https://www.youtube.com/watch?v=abcdefghijk")
        source.info = {"formats": [{}], "subtitles": {"zh": [1]},
                       "automatic_captions": {"zh": [1], "fr": [1]}}
        def produce(work, key, automatic):
            path = work / "track.zh.srt"
            self.assertFalse(path.exists())
            path.write_bytes((ROOT / "demo.srt").read_bytes() if automatic else b"bad")
            return path
        with patch.object(source, "run", side_effect=AssertionError), \
                patch.object(source, "captions", side_effect=produce) as captions:
            self.assertEqual(source.subtitles(None, "zh", "fun-asr-realtime")[0], CUES)
        self.assertEqual([c.args[1:] for c in captions.call_args_list], [("zh", False), ("zh", True)])

    def test_summary_fits_small_window_and_preserves_tail_citation(self):
        cues = [Cue(f"S{i:04}", i*60, (i+1)*60, "介绍本节课的主要内容和常见问题。" * 48)
                for i in range(18)]
        def respond(messages):
            ids = re.findall(r"S\d{4}", messages[-1].content)
            return AIMessage(content=json.dumps({"claims": [
                {"answer":"课程要点", "sources":[{"id": k}]} for k in ids[-3:]]}))
        raw = scripted()
        raw.invoke.side_effect = respond
        model = MeteredModel(raw, Usage(), ContextBudget(4096))
        result = summarize(model, cues, "概括内容")
        self.assertIn("S0017", result.evidence)
        self.assertIn(cues[-1].text, result.evidence)
        self.assertGreater(raw.invoke.call_count, 1)

    def test_recursive_merge_restricts_citations_to_each_group(self):
        cues = [Cue(f"S{i:04}", i, i+1, "课程内容需要分段概述。" * 50) for i in range(40)]
        seen, merges = set(), []
        def respond(messages):
            text = messages[-1].content
            ids = re.findall(r"S\d{4}", text)
            if "字幕：" in text:
                seen.update(ids)
            else:
                merges.append(set(ids))
            return AIMessage(content=json.dumps({"claims":[
                {"answer":"这一节讨论视频课程的关键内容。" * 6, "sources":[{"id":k}]}
                for k in ids[-3:]]}))
        raw = scripted()
        raw.invoke.side_effect = respond
        model = MeteredModel(raw, Usage(60), ContextBudget(2048))
        result = summarize(model, cues, "概括内容")
        self.assertTrue(result.complete)
        self.assertEqual(seen, {c.id for c in cues})
        self.assertGreater(len(merges), 1)
        self.assertIn("S0039", result.evidence)
        self.assertNotIn("S0039", merges[0])
