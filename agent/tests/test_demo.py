from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from videomind.core.agent import ask
from videomind.cli import main
from videomind.generation.demo import generate_demo
from videomind.video.media import Cue
from videomind.rag.retrieval import Retriever
from langchain_core.messages import AIMessage
from tests.test_review import CUES, ROOT, scripted


def payload(path):
    html = path.read_text(encoding="utf-8")
    return json.loads(re.search(r'id="spec">(.*?)</script>', html)[1])


def demo_request(question):
    return AIMessage(content="", tool_calls=[{
        "name": "create_demo", "args": {"request": question}, "id": "demo"
    }])


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))

    def test_demo_request_uses_video_without_frames(self):
        model = scripted(demo_request("动态演示这个算法"), {"kind": "three", "ids": ["S1"]},
                         {"results": ["R1"]})
        cues = [Cue(f"S{i}", i * 3, i * 3 + 3, "接下来用双指针求三数之和" if i == 1 else "继续")
                for i in range(200)]
        answer = ask(model, cues, "动态演示这个算法", link=lambda t: f"https://example.org?t={t}",
                     index=Retriever(cues, "keyword"))
        data = payload(Path(answer.splitlines()[-1]))
        self.assertEqual(data["kind"], "three")
        self.assertEqual(data["refs"][0]["url"], "https://example.org?t=3")
        self.assertEqual(model.invoke.call_count, 3)
        self.assertIn("create_demo", [t.name for t in model.bind_tools.call_args.args[0]])

    def test_named_demo_is_local(self):
        question = "给我生成一个两数之和动态演示 [2，3，4，6，8] 目标值为9"
        model = scripted(demo_request(question), {"results": ["R1"]})
        result = ask(model, CUES, question, index=Retriever(CUES, "keyword"))
        path = Path(result.splitlines()[-1])
        data = payload(path)
        self.assertEqual((data["kind"], data["values"], data["goal"]), ("two", [2,3,4,6,8], 9))
        self.assertNotEqual(generate_demo(question), path)
        self.assertNotIn("{{", path.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            generate_demo("三数之和 [1,2]")

    def test_cli_works_without_credentials(self):
        for argv in [["--demo", "二分查找"]]:
            with patch.object(sys, "argv", ["main.py", *argv, "--retrieval", "keyword"]), \
                    patch("videomind.config.model_from_env", side_effect=AssertionError), \
                    redirect_stdout(StringIO()) as out:
                main()
            self.assertTrue(Path(out.getvalue().strip().splitlines()[-1]).is_file())

    def test_cli_demo_command_uses_agent(self):
        question = "/demo 三数之和"
        model = scripted(demo_request(question), {"results": ["R1"]})
        with patch.object(sys, "argv", ["main.py", str(ROOT / "demo.srt"),
                                       "--ask", question, "--retrieval", "keyword"]), \
                patch("videomind.config.model_from_env", return_value=model), \
                redirect_stdout(StringIO()) as out:
            main()
        self.assertTrue(Path(out.getvalue().strip().splitlines()[-1]).is_file())
        model.bind_tools.assert_called_once()

    def test_video_plan_and_unknown_citation(self):
        model = scripted({"kind": "three", "ids": ["S1"]}, {"kind": "two", "ids": ["S2"]})
        cues = [Cue("S1", 62, 65, "双指针求三数之和")]
        data = payload(generate_demo("/demo", model=model, cues=cues, link=lambda t: "https://example.org"))
        self.assertEqual(data["refs"][0]["time"], "00:01:02")
        with self.assertRaisesRegex(ValueError, "未知字幕"):
            generate_demo("/demo", model=model, cues=cues)

    def test_lesson_is_data_only(self):
        attack = "</script><script>alert(1)</script>"
        step = dict(name="查找", state=attack, question="下一步？", choices=["是", "否"],
                    correct=0, why="来自字幕", id="S0001")
        model = scripted({"kind":"lesson","title":attack,"steps":[step]*3})
        path = generate_demo("/demo", model=model, cues=CUES)
        self.assertNotIn(attack, path.read_text(encoding="utf-8"))
        self.assertEqual(payload(path)["steps"][0]["state"], attack)
        step["correct"] = 5
        with self.assertRaisesRegex(ValueError, "下标"):
            generate_demo("/demo", model=scripted({"kind":"lesson","title":"缓存","steps":[step]*3}), cues=CUES)
