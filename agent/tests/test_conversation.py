import os
import sys
import unittest
from contextlib import chdir, closing, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from langchain_core.messages import AIMessage

from videomind.cli import build_parser, main
from videomind.config import configure_memory, model_from_env
from videomind.conversation import Conversation, entry_for
from videomind.core import decision
from videomind.core.runtime import MeteredModel, Usage
from videomind.intent import extract_source
from videomind.storage.library import Entry, Library
from videomind.video.chapters import ChapterBook
from videomind.video.media import Cue

from tests.test_chapters import chapter_reply
from tests.test_review import scripted


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.name = uuid4().hex
        for title in ("Redis", "My SQL"):
            Path(title+".srt").write_text("\n\n".join(
                f"{i+1}\n00:{i:02}:00,000 --> 00:{i+1:02}:00,000\n{title} 第{i+1}部分"
                for i in range(13)), encoding="utf8")

    def decisions(self, *actions):
        return self.enterContext(patch.object(Conversation, "decide", side_effect=actions))

    def conversation(self, name=None):
        args = build_parser().parse_args(["--retrieval", "keyword"])
        args.session = name
        configure_memory(args)
        return closing(Conversation(args))

    def test_config(self):
        args = build_parser().parse_args([])
        self.assertEqual((args.context_tokens, args.history_tokens, args.history_chars), (128000, 32000, 30000))
        with patch.dict(os.environ, VIDEOMIND_CONTEXT_TOKENS="64000", VIDEOMIND_MAX_OUTPUT_TOKENS="777",
                        API_KEY="test", MODEL="test", BASE_URL="https://example.org"):
            self.assertEqual(build_parser().parse_args([]).context_tokens, 64000)
            self.assertEqual(build_parser().parse_args(["--context-tokens", "8192"]).context_tokens, 8192)
            self.assertEqual(model_from_env().max_tokens, 777)

    def test_link_and_local_request(self):
        self.assertEqual(extract_source("请你帮我分析这个视频，视频的链接是：https://youtu.be/abcdefghijk。"),
                         ("https://www.youtube.com/watch?v=abcdefghijk", "请你帮我分析这个视频，视频的链接是：【本轮视频来源】。"))
        self.assertEqual(extract_source('请解释 "My SQL.srt"'), (str(Path("My SQL.srt").resolve()), "请解释 【本轮视频来源】"))
        with self.assertRaises(ValueError):
            extract_source("Redis.srt 和 My.srt")
        library = Library(self.name)
        library.visit(Entry("https://example.org/v?token=test", None, "临时"))
        self.assertFalse(Library(self.name).recent)

    def test_direct_chat(self):
        self.decisions(decision.load_video(analyze=True, summary=True), decision.switch_video())
        inputs = ["请分析 Redis.srt", "回到刚才的视频", "/exit"]
        with patch.object(sys, "argv", ["main.py", "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=inputs), patch("videomind.config.model_from_env"), \
                patch("videomind.core.agent.ask", return_value="Redis介绍") as ask, redirect_stdout(StringIO()) as out:
            main()
        self.assertNotIn("请选择", out.getvalue())
        self.assertIn("Redis介绍", out.getvalue())
        self.assertIn("请分析", ask.call_args_list[0].args[2])

    def test_named_and_temporary_switch_isolation(self):
        for name in (None, self.name):
            self.decisions(decision.load_video(), decision.load_video(), decision.switch_video(video=1),
                           decision.switch_video(video=1))
            with self.conversation(name) as chat:
                turn = lambda q: chat.turn(q, Usage())
                turn("Redis.srt")
                turn("/remember 复习持久化")
                turn('"My SQL.srt"')
                self.assertNotIn("复习持久化", turn("/memory").text)
                with self.assertRaises(ValueError):
                    turn("missing.srt")
                self.assertEqual(chat.library.items[chat.library.recent[0]].title, "My SQL.srt")
                turn("回到上一个视频")
                self.assertIn("复习持久化", turn("/memory").text)
                turn("/switch 2")
                turn("回到刚才那个 Redis 视频")
                self.assertIn("复习持久化", turn("/memory").text)
        self.assertFalse(Library(uuid4().hex).recent)

    def test_restart_advances_only_after_success(self):
        self.decisions(decision.load_video(), decision.resume_study(), decision.load_video(), decision.switch_video(video=1), decision.resume_study())
        with self.conversation(self.name) as chat:
            chat.turn("Redis.srt", Usage())
            book = ChapterBook(chat.active.view.cues)
            first, second = book.chapters
            with patch("videomind.config.model_from_env", return_value=scripted(chapter_reply(first))):
                self.assertIn("第 1 章", chat.turn("继续学习", Usage()).text)
            chat.turn('"My SQL.srt"', Usage())
            chat.turn("回到上一个视频", Usage())
        with self.conversation(self.name) as chat:
            with patch("videomind.config.model_from_env", return_value=scripted(chapter_reply(first), chapter_reply(first), chapter_reply(second))):
                with self.assertRaises(ValueError):
                    chat.turn("/resume", Usage())
                self.assertEqual(chat.active.memory.study()["cursor"], first.cues[-1].end)
                self.assertIn("第 2 章", chat.turn("继续昨天没看完的视频", Usage()).text)
                self.assertIn("末尾", chat.turn("/resume", Usage()).text)
                chat.turn("/clear", Usage())
                self.assertNotIn("cursor", chat.active.memory.study())

    def test_chat_and_agent_selection(self):

        with self.conversation(self.name) as chat:
            chat.load_video(entry_for("Redis.srt"))
            chat.load_video(entry_for("My SQL.srt"))
            current = chat.active
            switch = AIMessage(content="", tool_calls=[
                {"name":"video_task","args":{"video":1},"id":"select"}
            ])
            model = scripted(AIMessage(content="Java 中的多态"), switch)
            with patch("videomind.config.model_from_env", return_value=model), \
                    patch("videomind.core.agent.ask", return_value="Redis介绍"):
                self.assertIn("多态", chat.turn("什么是 Java 多态", Usage()).text)
                self.assertIs(current, chat.active)
                self.assertIn("Redis", chat.turn("请问 Redis 这段怎么解释", Usage()).text)
                self.assertIsNot(current, chat.active)
                self.assertNotIn("Java", str(chat.active.memory.rows(10)))

    def test_compare_validates_two_distinct_sources(self):
        self.decisions(decision.load_video(), decision.load_video(), decision.compare_videos(), decision.compare_videos())
        with self.conversation(self.name) as chat:
            chat.turn("Redis.srt", Usage())
            chat.turn('"My SQL.srt"', Usage())
            current = chat.active
            good = {"answer": "不同", "sources": [{"id":"AS0001"}, {"id":"BS0001"}]}
            bad = {"answer":"错误", "sources": [{"id":"AS0001"}]}
            with patch("videomind.config.model_from_env", return_value=scripted(good, bad)):
                result = chat.turn("对比这两个视频", Usage())
                self.assertIn("不同", result.text)
                self.assertIn("Redis 第1部分", result.evidence)
                self.assertIn("My SQL 第1部分", result.evidence)
                self.assertIn("证据不足", chat.turn("对比这两个视频", Usage()).text)
            self.assertIs(current, chat.active)
            self.assertFalse(current.memory.rows(1))

    def test_same_greeting_uses_model_and_history(self):
        model = scripted(AIMessage(content="欢迎来学习"), AIMessage(content="还可以对比课程"))
        with self.conversation() as chat, patch("videomind.config.model_from_env", return_value=model):
            self.assertEqual(chat.turn("你有什么功能", Usage()).text, "欢迎来学习")
            self.assertEqual(chat.turn("你有什么功能", Usage()).text, "还可以对比课程")
            self.assertIn("欢迎来学习", str(model.invoke.call_args))
            self.assertIn("VideoMind", model.invoke.call_args.args[0][0].content)
            chat.turn("/help", Usage())
            chat.turn("/videos", Usage())
            self.assertEqual(model.invoke.call_count, 2)

    def test_model_cannot_invent_file_or_use_unknown_parameter(self):
        fake = AIMessage(content="", tool_calls=[
            {"name": "load_video", "args": {"path":"Redis.srt"}, "id": "x"}
        ])
        model = scripted(fake, fake, fake)
        with self.conversation() as chat, patch("videomind.config.model_from_env", return_value=model):
            with self.assertRaises(ValueError):
                chat.turn("你好", Usage(1))
            with self.assertRaises(ValueError):
                chat.turn(str(Path("Redis.srt").resolve()), Usage(2))
            self.assertIsNone(chat.active)
            self.assertFalse(chat.library.items)
            self.assertNotIn(str(Path.cwd()), str(model.invoke.call_args))

    def test_decisions_control_load_range_evidence_and_memory(self):
        def call(name, **args):
            return AIMessage(content="", tool_calls=[{"id":"tool","name":name,"args":args}])
        raw = scripted(call("load_video", analyze=True, start=60, end=120, evidence=True),
                       call("update_learning", learning=[dict(quote="用 Java", field="示例语言", value="Java")]),
                       call("list_videos"))
        with self.conversation() as chat, patch("videomind.config.model_from_env", return_value=raw), \
                patch("videomind.core.agent.ask", return_value="片段要点") as execute:
            usage = Usage(3)
            result = chat.turn("帮我看看 Redis.srt 的第二分钟，附上原文", usage)
            self.assertTrue(result.show_evidence)
            self.assertEqual(usage.calls, 1)
            self.assertEqual(execute.call_args.kwargs["region"], (60, 120))
            self.assertIn("第二分钟", execute.call_args.args[2])
            self.assertIn("Java", chat.turn("之后用 Java 好了", Usage()).text)
            self.assertIn("Redis.srt", chat.turn("手边现在有啥", Usage()).text)
            self.assertEqual(execute.call_count, 1)

    def test_model_does_not_execute_quoted_commands(self):
        model = scripted(AIMessage(content="这是一个命令示例"))
        with self.conversation() as chat, patch("videomind.config.model_from_env", return_value=model):
            chat.load_video(entry_for("Redis.srt"))
            chat.turn("/remember test", Usage())
            chat.turn("如果输入 /clear 会发生什么？", Usage())
            self.assertEqual(chat.active.memory.note(), "test")

    def test_four_hours_stage_cache_and_tail(self):
        cues = [Cue(f"S{i:04}", i*60, (i+1)*60, f"第{i}分钟") for i in range(240)]
        book = ChapterBook(cues)
        chapters = book.chapters
        self.assertGreater(len(chapters), 22)
        replies = [chapter_reply(c) for c in chapters]
        stages = [chapters[i:i+6] for i in range(0, len(chapters), 6)]
        replies += [chapter_reply(group[-1]) for group in stages if len(group) > 1]
        last = chapter_reply(chapters[-1])
        usage = Usage(96)
        result = book.overview(MeteredModel(scripted(*replies, last), usage), "全片")
        self.assertIn("S0239", result.evidence)
        self.assertEqual(usage.calls, len(replies)+1)
        model = scripted(last)
        ChapterBook(cues).overview(model, "重新概括")
        model.invoke.assert_called_once()
