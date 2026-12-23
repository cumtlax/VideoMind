"""使用真实的 prompt_toolkit 按键处理和屏幕渲染，无需系统终端。"""

import asyncio
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from videomind.cli import main
from videomind.core.decision import video_task
from videomind.commands import BY_NAME, COMMANDS, help_text
from videomind.terminal import SlashCompleter, create_session, question_reader

from tests.test_review import ROOT


class TerminalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pipe = self.enterContext(create_pipe_input())
        self.session = create_session(input=self.pipe, output=DummyOutput())
        self.rendered = asyncio.Event()
        self.session.app.after_render += self.after_render
        self.task = asyncio.create_task(self.session.prompt_async())
        self.addAsyncCleanup(self.stop)
        await self.wait_for_screen()

    def after_render(self, app):
        self.rendered.set()

    async def wait_for_screen(self):
        await asyncio.wait_for(self.rendered.wait(), 3)
        self.rendered.clear()

    async def stop(self):
        if not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    @property
    def buffer(self):
        return self.session.default_buffer

    def screen(self):
        screen = self.session.app.renderer.last_rendered_screen
        return "\n".join("".join(row[i].char for i in sorted(row)) for row in screen.data_buffer.values())

    async def type_keys(self, keys, expected):
        self.pipe.send_text(keys)
        async with asyncio.timeout(3):
            while True:
                await self.wait_for_screen()
                self.assertFalse(self.task.done(), "命令被提前提交")
                if self.buffer.text == expected:
                    return

    async def submit(self, keys, expected):
        self.pipe.send_text(keys)
        self.assertEqual(await asyncio.wait_for(self.task, 3), expected)

    async def test_slash_filters_screen_backspace_and_tab(self):
        await self.type_keys("/", "/")
        self.assertEqual(len(self.buffer.complete_state.completions), len(COMMANDS))
        self.assertIn("/chapters", self.screen())
        self.assertIn("概括视频内容", self.screen())
        await self.type_keys("me", "/me")
        self.assertNotIn("/chapters", self.screen())
        self.assertIn("查看学习记忆", self.screen())
        await self.type_keys("\x7f\x7f", "/")
        self.assertIn("/chapters", self.screen())
        await self.type_keys("me\t", "/memory")
        self.assertIsNone(self.buffer.complete_state)
        await self.submit("\r", "/memory")

    async def test_arrow_select_then_enter_waits_for_argument(self):
        await self.type_keys("/ch\x1b[B\r", "/chapter ")
        self.assertIsNone(self.buffer.complete_state)
        await self.submit("2\r", "/chapter 2")

    async def test_exact_match_and_arrow_wrap(self):
        await self.type_keys("/chapter", "/chapter")
        self.assertEqual(self.buffer.complete_state.current_completion.text, "/chapter")
        await self.submit("\x1b[A\r", "/chapters")

    async def test_esc_preserves_prefix_and_tab_reopens(self):
        await self.type_keys("/me", "/me")
        self.pipe.send_text("\x1b")
        async with asyncio.timeout(3):
            while self.buffer.complete_state is not None:
                await self.wait_for_screen()
        self.assertEqual(self.buffer.text, "/me")
        self.assertNotIn("查看学习记忆", self.screen())
        await self.submit("\t\r", "/memory")

    async def test_partial_destructive_command_does_not_execute(self):
        await self.type_keys("/cl\r", "/clear")
        await self.submit("\r", "/clear")

    async def test_fast_typing_optional_parameter(self):
        await self.submit("/de\t三数之和\r", "/demo 三数之和")

    async def test_plain_question(self):
        await self.submit("请比较 HTTP/2 和 HTTP/3\r", "请比较 HTTP/2 和 HTTP/3")


class CommandTests(unittest.TestCase):
    def test_no_menu_in_arguments_or_mid_line(self):
        for text in ("", "普通问题", "https://example.org/", "/range 0", "/demo /me", "/unknown"):
            self.assertFalse(list(SlashCompleter().get_completions(Document(text), None)))
        self.assertFalse(list(SlashCompleter().get_completions(Document("/memory", 2), None)))

    def test_catalog_matches_help(self):
        self.assertEqual(len(COMMANDS), len(BY_NAME))
        for cmd in COMMANDS:
            self.assertIn(cmd.name, help_text())
            self.assertIn(cmd.description, help_text())

    def test_pipe_falls_back_to_input(self):
        with (
            patch("sys.stdin", StringIO("/memory\n")),
            redirect_stdout(StringIO()),
            patch("videomind.terminal.create_session", side_effect=AssertionError),
        ):
            self.assertEqual(question_reader()(), "/memory")

    @unittest.skipUnless(sys.platform == "win32", "Windows 控制台")
    def test_windows_native_console_even_when_term_is_dumb(self):
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("sys.stdout.isatty", return_value=True),
            patch("videomind.terminal.is_dumb_terminal", return_value=True),
            patch("prompt_toolkit.output.defaults.create_output", return_value=DummyOutput()) as output,
            patch("videomind.terminal.create_session") as create,
        ):
            question_reader()
            create.assert_called_once_with(output=output.return_value)

    def test_single_summary_uses_agent_without_terminal(self):
        args = ["main.py", str(ROOT / "demo.srt"), "--retrieval", "keyword", "--ask", "/summary"]
        with (
            patch.object(sys, "argv", args),
            redirect_stdout(StringIO()) as output,
            patch("videomind.terminal.question_reader", side_effect=AssertionError),
            patch("videomind.config.model_from_env"),
            patch("videomind.conversation.Conversation.decide", return_value=video_task(summary=True)),
            patch("videomind.core.agent.ask", return_value="概括完成") as ask,
        ):
            main()
        self.assertEqual(ask.call_args.args[2], "概括视频内容")
        self.assertIn("概括完成", output.getvalue())
