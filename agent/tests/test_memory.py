from contextlib import chdir, closing
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from videomind.core.agent import ask
from videomind.video.media import read_srt
from videomind.memory import Memory
from videomind.cli import main
from videomind.core.decision import video_task
from videomind.rag.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[2] / "examples"
SOURCE = ROOT / "demo.srt"
CUES = read_srt(SOURCE)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(tmp))

    def memory(self, name="course", source=SOURCE, cues=CUES):
        if name == "course":
            name = Path.cwd().name
        return self.enterContext(closing(Memory(source, cues, name)))

    def test_default_is_ephemeral(self):
        self.memory(None).save("问题", "回答")
        self.assertEqual(self.memory(None).context("追问"), [])
        self.assertFalse(Path(".videomind").exists())

    def test_process_restart_and_clear(self):
        tmp_name = "课程" + Path.cwd().name
        with closing(Memory(SOURCE, CUES, tmp_name)) as first:
            first.save("缓存多久", "60 秒")
            first.command("/remember 结合 Java 举例")

        def cli(command):
            return subprocess.check_output(
                [sys.executable, str(ROOT.parent / "main.py"), str(SOURCE),
                 "--session", tmp_name, "--ask", command], encoding="utf-8")

        self.assertIn("60 秒", cli("/history"))
        self.assertIn("Java", cli("/memory"))
        cli("/clear")
        self.assertEqual(self.memory(tmp_name).context("缓存多久"), [])

    def test_cli_saves_and_resumes_single_questions(self):
        name = Path.cwd().name
        argv = ["main.py", str(SOURCE), "--session", name, "--retrieval", "keyword", "--ask"]
        with patch("videomind.conversation.Conversation.decide", return_value=video_task()), patch("videomind.config.model_from_env"), patch("videomind.core.agent.ask", return_value="示例回复") as ask_mock, \
                redirect_stdout(StringIO()):
            for question in ["第一问", "继续"]:
                with patch.object(sys, "argv", [*argv, question]):
                    main()
        self.assertEqual([msg.content for msg in ask_mock.call_args.args[4]], ["第一问", "示例回复"])
        self.assertEqual(len(self.memory(name).rows(10)), 2)

    def test_scope_and_forget(self):
        a = self.memory()
        a.save("缓存", "60 秒")
        a.command("/remember 学习目标")
        other = Path("other.srt")
        other.write_bytes(SOURCE.read_bytes())
        self.assertFalse(self.memory(source=other).context("缓存"))
        changed = [replace(CUES[0], text="新内容"), *CUES[1:]]
        self.assertFalse(self.memory(cues=changed).context("缓存"))
        b = self.memory("independent" + Path.cwd().name)
        self.assertFalse(b.context("缓存"))
        b.save("其他", "保留")
        a.command("/forget")
        self.assertEqual(a.note(), "")
        self.assertIn("60 秒", a.command("/history"))
        a.command("/clear")
        self.assertIn("保留", b.command("/history"))

    def test_compaction_and_budget(self):
        mem = self.memory()
        mem.command("/remember 多举例")
        mem.save("第一课", "前言。" + "其他内容。" * 80 + "布隆过滤器存在误判。\n[S0003] 旧引文")
        mem.save("无关话题", "天气")
        mem.save("上一个问题", "甲" * 4000)
        mem.save("最新问题", "乙" * 4000)
        history = mem.context("布隆过滤器呢？")
        text = "".join(m.content for m in history)
        self.assertIn("布隆过滤器存在误判", text)
        self.assertNotIn("旧引文", text)
        self.assertNotIn("天气", text)
        self.assertEqual(history[-2].content, "最新问题")
        self.assertEqual(mem.context("继续", 0), [])
        for size in (1, 100, 550, 3000):
            self.assertLessEqual(sum(len(m.content) for m in mem.context("继续", size)), size)

    def test_old_quote_cannot_be_reused(self):
        mem = self.memory()
        mem.save("缓存多久", "空值缓存 60 秒")
        model = Mock()
        model.bind_tools.return_value = model
        draft = {"answer": "60 秒", "sources": [{"id": "S0002", "quote": "空值缓存 60 秒"}]}
        model.invoke.side_effect = [AIMessage(content=json.dumps(draft)),
                                    AIMessage(content='{"answer":"","sources":[]}')]
        result = ask(model, CUES, "它呢", history=mem.context("它呢"), index=Retriever(CUES, "keyword"))
        self.assertIn("不足", result)
        self.assertEqual(model.invoke.call_count, 2)

    def test_reviewer_does_not_receive_history(self):
        mem = self.memory()
        mem.save("旧话题", "历史独有短语")
        model = Mock()
        model.bind_tools.return_value = model
        model.invoke.side_effect = [AIMessage(content=json.dumps(data)) for data in [
            {"tasks": [{"question": "缓存多久", "query": "空值缓存", "visual": False}]},
            {"answer": "60 秒", "sources": [{"id": "S0002", "quote": "空值缓存 60 秒"}]},
            {"passed": True}]]
        result = ask(model, CUES, "它呢", history=mem.context("它呢"),
                     index=Retriever(CUES, "keyword"), strategy="deep")
        self.assertIn("60 秒", result)
        planner, executor, reviewer = model.invoke.call_args_list
        self.assertIn("历史独有短语", str(planner))
        self.assertIn("历史独有短语", str(executor))
        self.assertNotIn("历史独有短语", str(reviewer))
