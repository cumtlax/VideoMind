"""模块边界、独立服务调用和工具协议回归。"""

import ast
import unittest
from contextlib import closing
from graphlib import TopologicalSorter
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from videomind.agent import ask
from videomind.core.agent import ask as core_ask
from videomind.memory import Memory
from videomind.service import Session
from videomind.tools.registry import ToolRegistry
from videomind.tools.state import Budget, ToolContext
from videomind.video.timeline import Timeline

from tests.test_evidence import request
from tests.test_review import CUES, GOOD, scripted


class ArchitectureTests(unittest.TestCase):
    def test_module_dependencies(self):
        package = Path(__file__).resolve().parents[1] / "src" / "videomind"
        graph = TopologicalSorter()
        for file in package.rglob("*.py"):
            name = "videomind." + ".".join(file.relative_to(package).with_suffix("").parts)
            name = name.removesuffix(".__init__")
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("videomind"):
                    continue
                module = import_module(node.module)
                for item in node.names:
                    target = node.module
                    if (
                        hasattr(module, "__path__")
                        and (Path(module.__file__).parent / (item.name + ".py")).exists()
                    ):
                        target += "." + item.name
                    else:
                        self.assertTrue(hasattr(module, item.name), (name, target, item.name))
                    if name != "videomind.__main__":
                        self.assertNotEqual(target, "videomind.cli")
                    if name.startswith("videomind.storage."):
                        self.assertFalse(target.startswith(("videomind.memory", "videomind.service")))
                    graph.add(name, target)
        list(graph.static_order())
        self.assertIs(ask, core_ask)

    def registry(self, *, video=None, visual=False):
        return ToolRegistry(
            ToolContext(
                model=None,
                cues=CUES,
                question="缓存多久",
                video=video,
                history=(),
                trace=False,
                index=None,
                budget=Budget(),
                link=None,
                memory=None,
                book=None,
                coverage="",
                region=None,
                restricted=0,
                scope=None,
                visual=visual,
                required=set(),
                need_quote=False,
            )
        )

    def test_tool_contract_and_visibility(self):
        tools = self.registry(video="lesson.mp4").by_name
        self.assertEqual(
            {name: list(t.args) for name, t in tools.items()},
            {
                "search_video": ["query", "chapter"],
                "get_transcript": ["start", "end"],
                "get_frames": ["timestamps"],
                "summarize_video": ["request", "chapter", "outline"],
                "create_demo": ["request", "reuse_previous"],
            },
        )
        self.assertNotIn("get_frames", self.registry().by_name)
        self.assertEqual(
            set(self.registry(video="lesson.mp4", visual=True).by_name),
            {"search_video", "get_transcript", "get_frames"},
        )

    def test_tool_state_is_request_local(self):
        first, second = self.registry(), self.registry()
        call = {"id": "t1", "name": "get_transcript", "args": {"start": 0, "end": 7}}
        self.assertIn("S0002", first.invoke(call).content)
        self.assertIn("已执行", first.invoke(call).content)
        first.ctx.record_result("first", {})
        self.assertFalse(second.ctx.seen)
        self.assertEqual(second.ctx.budget.tools, 8)
        with self.assertRaises(ValueError):
            second.ctx.deliver(["R1"])
        self.assertIn("S0002", second.invoke(call).content)

    def test_session_without_cli(self):
        model = scripted(request("空值缓存"), GOOD)
        with (
            closing(Timeline(CUES, "keyword")) as timeline,
            closing(Memory(None, (), media_id="service-test")) as memory,
            patch("builtins.input", side_effect=AssertionError),
            patch("videomind.config.model_from_env", side_effect=AssertionError),
        ):
            session = Session(timeline, timeline.load(), memory, model=model)
            reply = session.answer("空值缓存多久？")
            self.assertIn("60 秒", reply.text)
            self.assertEqual(memory.rows(1), [("空值缓存多久？", reply.text)])
            self.assertTrue(session.select((0, 7)).coverage)
            self.assertFalse(session.select(None).coverage)
