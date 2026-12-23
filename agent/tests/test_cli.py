from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from videomind.core.decision import video_task, load_video
from videomind.cli import choose_source, main
from videomind.video.online import OnlineVideo
from tests.test_review import CUES, GOOD, scripted
from tests.test_overview import summary_model
from tests.test_evidence import request

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class CliTests(unittest.TestCase):
    def setUp(self):
        self.decide = self.enterContext(patch("videomind.conversation.Conversation.decide", return_value=video_task()))

    def test_evidence_command_reuses_checked_answer(self):
        model = summary_model(GOOD)
        argv = ["main.py", str(EXAMPLES / "demo.srt"), "--retrieval", "keyword"]
        inputs = ["概括视频内容", "/evidence", "/clear", "/evidence", "/exit"]
        with patch.object(sys, "argv", argv), patch("builtins.input", side_effect=inputs), \
                patch("videomind.config.model_from_env", return_value=model), \
                redirect_stdout(StringIO()) as out:
            main()
        self.assertEqual(model.invoke.call_count, 3)
        self.assertEqual(out.getvalue().count("[S0002]"), 1)
        self.assertIn("暂无可展示的回答依据", out.getvalue())
        self.assertLess(out.getvalue().index("关键时间点"), out.getvalue().index("[S0002]"))

    def test_evidence_flag_expands_single_answer(self):
        argv = ["main.py", str(EXAMPLES / "demo.srt"), "--retrieval", "keyword",
                "--ask", "概括视频内容", "--evidence"]
        with patch.object(sys, "argv", argv), \
                patch("videomind.config.model_from_env", return_value=summary_model(GOOD)), \
                redirect_stdout(StringIO()) as out:
            main()
        self.assertIn("[S0002]", out.getvalue())
        self.assertIn(CUES[1].text, out.getvalue())

    def test_regular_answer_only_shows_subtitles_on_demand(self):
        argv = ["main.py", str(EXAMPLES / "demo.srt"), "--retrieval", "keyword"]
        for args in ([], ["--evidence"]):
            model = scripted(request("空值缓存"), GOOD)
            with patch.object(sys, "argv", argv + args), \
                    patch("builtins.input", side_effect=["空值缓存多久？", "/evidence", "/exit"]), \
                    patch("videomind.config.model_from_env", return_value=model), redirect_stdout(StringIO()) as out:
                main()
            self.assertEqual(out.getvalue().count("[S0002]"), 2 if args else 1)
            self.assertEqual(model.invoke.call_count, 2)

    def test_local_selection_retries_and_accepts_quoted_path(self):
        answers = ["wrong", "1", "", str(EXAMPLES), '"'+str(EXAMPLES / "demo.mp4")+'"']
        with patch("builtins.input", side_effect=answers), redirect_stdout(StringIO()) as output:
            result = choose_source()
        self.assertEqual(Path(result), EXAMPLES / "demo.mp4")
        self.assertIn("请输入 1 或 2", output.getvalue())
        self.assertIn("找不到", output.getvalue())

    def test_link_selection_retries_without_network(self):
        with patch("builtins.input", side_effect=["2", "not a link", "https://youtu.be/abcdefghijk"]), \
                redirect_stdout(StringIO()):
            self.assertEqual(choose_source(), "https://www.youtube.com/watch?v=abcdefghijk")

    def test_exit_before_preprocessing(self):
        for answers in [["/exit"]]:
            with patch.object(sys, "argv", ["main.py"]), \
                    patch("builtins.input", side_effect=answers), \
                    patch("videomind.video.timeline.Retriever") as index, redirect_stdout(StringIO()):
                main()
                index.assert_not_called()

    def test_menu_local_then_question(self):
        self.decide.side_effect = [load_video(), video_task(), video_task()]
        answers = [str(EXAMPLES / "demo.mp4"), "空值缓存多久", "/exit"]
        with patch.object(sys, "argv", ["main.py", "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=answers), \
                patch("videomind.config.model_from_env"), \
                patch("videomind.core.agent.ask", return_value="缓存60秒") as ask, \
                redirect_stdout(StringIO()) as output:
            main()
        self.assertEqual(ask.call_args.args[2], "空值缓存多久")
        self.assertIsNone(ask.call_args.args[3])
        self.assertIn("资料已准备好", output.getvalue())
        self.assertIn("缓存60秒", output.getvalue())

    def test_menu_link_then_question(self):
        self.decide.side_effect = [load_video(), video_task()]
        answers = ["https://youtu.be/abcdefghijk", "视频讲什么", "/exit"]
        with patch.object(sys, "argv", ["main.py", "--vision", "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=answers), \
                patch.object(OnlineVideo, "subtitles", return_value=(CUES, EXAMPLES / "demo.srt")), \
                patch("videomind.config.model_from_env"), \
                patch("videomind.core.agent.ask", return_value="Redis") as ask, \
                redirect_stdout(StringIO()):
            main()
        self.assertIsInstance(ask.call_args.args[3], OnlineVideo)
        self.assertEqual(ask.call_args.args[2], "视频讲什么")

    def test_interactive_error_keeps_question_loop(self):
        self.decide.side_effect = [load_video(), video_task(), video_task()]
        answers = [str(EXAMPLES / "demo.mp4"), "第一次", "再问一次", "/exit"]
        with patch.object(sys, "argv", ["main.py", "--retrieval", "keyword"]), \
                patch("builtins.input", side_effect=answers), \
                patch("videomind.config.model_from_env"), \
                patch("videomind.core.agent.ask", side_effect=[ValueError("引用无效"), "缓存60秒"]) as ask, \
                redirect_stdout(StringIO()) as output:
            main()
        self.assertEqual(ask.call_count, 2)
        self.assertIn("本次回答未完成", output.getvalue())
        self.assertIn("缓存60秒", output.getvalue())
