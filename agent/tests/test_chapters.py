from contextlib import chdir, closing, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from videomind.core.agent import ask
from videomind.video.chapters import ChapterBook, divide
from videomind.cli import main
from videomind.video.media import Cue
from videomind.memory import Memory
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_review import CUES, GOOD, ROOT, scripted


def chapter_reply(chapter):
    return {"title": f"课题{chapter.number}", "claims": [
        {"answer": f"要点{chapter.number}", "sources": [{"id": chapter.cues[-1].id}]}]}


class ChapterTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.cues = [Cue(f"S{i:04}", i * 30, (i + 1) * 30,
                         "首先介绍缓存穿透。" if i < 12 else
                         "接下来我们看主从复制。" if i == 12 else "复制时需要同步数据。")
                     for i in range(24)]
        self.book = ChapterBook(self.cues)
        self.first, self.second = self.book.chapters

    def test_topic_change_and_complete_coverage(self):
        self.assertEqual(self.second.cues[0].start, 360)
        self.assertEqual(self.first.cues + self.second.cues, self.cues)
        self.assertEqual(divide(CUES), [CUES])
        sparse = [Cue("S1", 0, 1, "开始"), Cue("S2", 2200, 2203, "结尾")]
        self.assertEqual([c for group in divide(sparse) for c in group], sparse)

    def test_resume_with_small_budget_across_instances_and_rebuild_links(self):
        first = MeteredModel(scripted(chapter_reply(self.first)), Usage(1))
        with self.assertRaisesRegex(ValueError, "第 2 章"):
            self.book.outline(first)
        self.assertTrue(self.first.path.exists())
        self.assertFalse(self.second.path.exists())
        second = scripted(chapter_reply(self.second))
        result = ChapterBook(self.cues, link=lambda t: f"https://example.org?t={t}").outline(second)
        second.invoke.assert_called_once()
        self.assertIn("要点1", result.brief)
        self.assertIn("要点2", result.brief)
        self.assertIn("https://example.org?t=330", result.evidence)
        self.assertNotIn("https:", self.second.path.read_text(encoding="utf8"))
        self.assertEqual(len(ChapterBook(self.cues).prepare(None)), 2)

    def test_single_chapter_does_not_generate_neighbors(self):
        model = scripted(chapter_reply(self.second))
        result = self.book.outline(model, 2)
        self.assertIn("第 2 章", result.brief)
        self.assertIn("S0023", result.evidence)
        self.assertFalse(self.first.path.exists())
        for n in (-1, 0, 3):
            with self.assertRaisesRegex(ValueError, "章节编号"):
                self.book.outline(model, n)
        model.invoke.assert_called_once()

    def test_no_history_or_personal_query_in_shared_cache(self):
        history = [HumanMessage(content="历史专用信息")]
        model = scripted(chapter_reply(self.first), chapter_reply(self.second),
                         {"answer": "个人总结", "sources": [{"id": "S0023"}]})
        overview = self.book.overview(model, "私人提问", history)
        for call in model.invoke.call_args_list[:-1]:
            self.assertNotIn("私人提问", str(call))
            self.assertNotIn("历史专用信息", str(call))
        self.assertIn("私人提问", str(model.invoke.call_args))
        self.assertIn("历史专用信息", str(model.invoke.call_args))
        self.assertIn("S0023", overview.evidence)
        for chapter in self.book.chapters:
            self.assertNotIn("个人总结", chapter.path.read_text(encoding="utf8"))
        repeat = scripted({"answer":"再次总结", "sources":[{"id":"S0011"}]})
        self.assertIn("再次总结", ChapterBook(self.cues).overview(repeat, "新的问题").brief)
        repeat.invoke.assert_called_once()

    def test_corrupt_and_cross_chapter_references_never_reused(self):
        with self.assertRaisesRegex(ValueError, "未知证据"):
            self.book.outline(scripted(chapter_reply(self.second)), 1)
        self.assertFalse(self.first.path.exists())
        self.book.outline(scripted(chapter_reply(self.first)), 1)
        data = json.loads(self.first.path.read_text(encoding="utf8"))
        data["claims"][0]["sources"][0]["quote"] = "伪造的字幕"
        for broken in ("{", "[]", json.dumps(data)):
            self.first.path.write_text(broken, encoding="utf8")
            raw = scripted(chapter_reply(self.first))
            result = self.book.outline(raw, 1)
            self.assertNotIn("伪造", result.evidence)
            raw.invoke.assert_called_once()

    def test_cache_identity_and_refresh(self):
        self.book.outline(scripted(chapter_reply(self.first), chapter_reply(self.second)))
        edited = [*self.cues[:-1], replace(self.cues[-1], text="修改结尾")]
        book = ChapterBook(edited)
        self.assertEqual(book.chapters[0].path, self.first.path)
        self.assertNotEqual(book.chapters[1].path, self.second.path)
        with patch.dict(os.environ, {"MODEL": "other-model-for-test"}):
            self.assertNotEqual(ChapterBook(self.cues).chapters[0].path, self.first.path)
        fresh = ChapterBook(self.cues, refresh=True)
        model = scripted(dict(chapter_reply(self.first), title="更新后的标题"))
        self.assertIn("更新后的标题", fresh.outline(model, 1).brief)
        self.assertIn("更新后的标题", fresh.outline(model, 1).brief)
        model.invoke.assert_called_once()

    def test_agent_selects_chapter_by_number(self):
        tool = AIMessage(content="", tool_calls=[{"name": "summarize_video", "id": "section",
                                                   "args": {"request": "第二章", "chapter": 2}}])
        model = scripted(tool, chapter_reply(self.second), {"results": ["R1"]})
        with closing(Memory(ROOT / "demo.srt", self.cues, "course")) as mem:
            reply = ask(model, self.cues, "第二章讲什么？", book=self.book,
                        index=Retriever(self.cues, "keyword"), memory=mem)
            mem.save("第二章讲什么？", reply)
        with closing(Memory(ROOT / "demo.srt", self.cues, "course")) as mem:
            self.assertIn("第 2 章", mem.command("/state"))
            self.assertNotIn("summary", mem.study())
            self.assertEqual(mem.study()["chapter"]["start"], 360)
            self.assertTrue(any(m.id == "vm-chapter" for m in mem.context("这一章的重点呢")))
            mem.command("/clear")
            self.assertEqual(mem.study(), {})
        self.assertIn("课题2", reply)
        self.assertNotIn("课题1", reply)

    def test_cli_warm_cache_works_without_creating_client(self):
        source = str(ROOT / "demo.srt")
        with patch.object(sys, "argv", ["main.py", source, "--chapters"]), \
                patch("videomind.config.model_from_env", return_value=scripted(GOOD)), \
                redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("第 1 章", output.getvalue())
        with patch.object(sys, "argv", ["main.py", source, "--chapter", "1", "--evidence"]), \
                patch("videomind.config.model_from_env", side_effect=AssertionError), \
                patch("videomind.video.timeline.Retriever", side_effect=AssertionError), redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("[S0002]", output.getvalue())
        with patch.object(sys, "argv", ["main.py", source, "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=["/chapters", "/chapter 5", "/chapter 1", "/state", "/evidence", "/exit"]), \
                patch("videomind.config.model_from_env", side_effect=AssertionError), redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("章节编号", output.getvalue())
        self.assertIn("最近查看", output.getvalue())
        self.assertIn("[S0002]", output.getvalue())

    def test_multi_packet_chapter_keeps_original_fragment_on_reload(self):
        cues = [Cue("S0001", 0, 400, "讲解核心内容。" * 1300)]
        book = ChapterBook(cues)
        def respond(messages):
            import re
            ids = re.findall(r"S0001-\d+", messages[-1].content)
            return AIMessage(content=json.dumps({"title":"课程概要", "claims":[
                {"answer":"讲解核心内容", "sources":[{"id":ids[-1]}]}]}))
        model = scripted()
        model.invoke.side_effect = respond
        result = book.outline(model, 1)
        self.assertGreater(model.invoke.call_count, 1)
        self.assertIn("[S0001-", result.evidence)
        self.assertEqual(result, ChapterBook(cues).outline(None, 1))

    def test_budget_shortage_does_not_cache_partial_result(self):
        model = MeteredModel(scripted(chapter_reply(self.first)), Usage(1))
        with self.assertRaisesRegex(ValueError, "第 2 章"):
            self.book.overview(model, "概括视频内容")
        self.assertTrue(self.first.path.is_file())
        self.assertFalse(self.second.path.exists())
        model = MeteredModel(scripted(chapter_reply(self.second)), Usage(1))
        fallback = ChapterBook(self.cues).overview(model, "概括视频内容")
        self.assertFalse(fallback.complete)
        self.assertIn("未完成全片汇总", fallback.brief)
        self.assertIn("要点1", fallback.brief)
        self.assertIn("要点2", fallback.brief)
