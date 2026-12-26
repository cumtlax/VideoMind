"""终端入口、命令补全与工具边界。"""

import unittest
from importlib.metadata import distribution
from uuid import uuid4

from prompt_toolkit.document import Document
from videomind.cli.app import VideoMindCLI, run
from videomind.cli.commands import COMMANDS
from videomind.cli.terminal import SlashCompleter
from videomind.context.session import ToolContext
from videomind.core.tools import build_tools
from videomind.workflow.worker import run as run_worker


class CliTests(unittest.TestCase):
    def test_installed_entry_points(self):
        entries = {e.name: e for e in distribution("videomind-agent").entry_points}
        self.assertIs(entries["videomind"].load(), run)
        self.assertIs(entries["videomind-worker"].load(), run_worker)

    def test_completion_and_help_share_catalog(self):
        cli = VideoMindCLI.__new__(VideoMindCLI)
        cli.conversation_id, cli.current_video_id, cli.vision = uuid4(), None, False

        def choices(text):
            return [c.text for c in SlashCompleter().get_completions(Document(text), None)]

        names = [c.name for c in COMMANDS]
        self.assertEqual(
            names, ["/help", "/videos", "/progress", "/history", "/cache", "/compact", "/clear", "/exit"]
        )
        self.assertEqual(choices("/"), names)
        self.assertEqual(choices("/cl"), ["/clear"])
        self.assertEqual(choices("https://example.org/"), [])
        self.assertEqual([line.split()[0] for line in cli.command("/help").splitlines()], names)

    def test_tool_contract(self):
        tools = build_tools(ToolContext(uuid4()))
        self.assertEqual(
            [t.name for t in tools],
            ["load_video", "search_video", "get_video_content", "get_frames", "create_output"],
        )
