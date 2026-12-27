"""中英文展示、字幕选择和证据保真。"""

import json
import subprocess
import unittest
from contextlib import chdir
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.cli.app import VideoMindCLI
from videomind.context.session import ToolContext
from videomind.core.evidence import clean_answer
from videomind.core.tools import build_tools
from videomind.generation.demo import generate_demo
from videomind.generation.overview import reviewed_summary, write_note
from videomind.storage.models import SessionVideo
from videomind.video.captions import CaptionLinks, caption_tracks, choose_track
from videomind.video.media import Cue
from videomind.video.prepare import subtitles
from videomind.workflow.media import sidecar

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "demo.mp4"
TRACK = "1\n00:00:00,000 --> 00:00:01,000\n"


class LanguageTests(unittest.TestCase):
    def test_answers_preserve_input(self):
        for text in (
            "这是什么？怎么了？老幺、幺鸡。",
            "What is GPT-4? Redis / LangChain 3.5%",
            r"D:\课程\视频.mp4",
        ):
            self.assertEqual(clean_answer(text), text)
        self.assertEqual(clean_answer("什幺"), "什幺")

    def test_platform_tracks(self):
        info = {"subtitles": {k: [{}] for k in ("ko", "fr", "zh-Hant", "zh-Hans", "en")}}
        self.assertEqual(choose_track(info, "auto"), ("zh-Hans", False))
        info["automatic_captions"] = {"en-orig": [{}], "ja": [{}]}
        self.assertEqual(choose_track(info, "auto"), ("en", False))
        self.assertIsNone(choose_track(info, "zh-TW"))
        self.assertIsNone(choose_track({"subtitles": {"zh-TW": [{}]}}, "auto"))
        self.assertEqual(choose_track({"subtitles": {"ai-zh": [{}]}}, "auto"), ("ai-zh", False))
        self.assertEqual(caption_tracks({"subtitles": {"fr": [{}], "ja": [{}]}}, "auto"), [])

    def test_site_caption_links(self):
        parser = CaptionLinks("https://example.com/index")
        parser.feed(
            '<video src="/a.mp4"></video><a href="a.ja.srt"></a><a href="a.en.vtt"></a><a href="a.zh-CN.srt"></a>'
        )
        self.assertEqual(parser.match("auto"), "https://example.com/a.zh-CN.srt")
        self.assertEqual(parser.match("en"), "https://example.com/a.en.vtt")

    def test_sidecar_tracks(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        video = folder / "clip.mp4"
        for lang in ("zh-TW", "English", "zh-Hans", "ja"):
            (folder / f"clip.{lang}.srt").write_text(TRACK + lang, encoding="utf8")
        self.assertEqual(sidecar(video).name, "clip.zh-Hans.srt")
        video.with_suffix(".srt").write_text(TRACK + "原文", encoding="utf8")
        self.assertEqual(sidecar(video), video.with_suffix(".srt"))

    def test_real_embedded_tracks(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(chdir(folder))
        args = ["ffmpeg", "-v", "error", "-i", str(FIXTURE)]
        for language in ("fra", "eng", "zho"):
            path = folder / f"{language}.srt"
            path.write_text(TRACK + language, encoding="utf8")
            args.extend(["-i", str(path)])
        args += ["-map", "0:v", "-map", "1:s", "-map", "2:s", "-map", "3:s", "-c", "copy"]
        for i, language in enumerate(("fra", "eng", "zho")):
            args.extend([f"-metadata:s:s:{i}", "language=" + language])
        video = folder / "clip.mkv"
        subprocess.run([*args, str(video)], check=True)
        self.assertEqual(subtitles(video)[0][0].text, "zho")

    def test_summary_and_note_keep_raw_evidence(self):
        model = Mock()
        original = Cue("S0001", 0, 2, "为什么使用 Redis？")
        ok = AIMessage(content='{"verdict":"supported"}')
        for answer, label in [("为什么使用 Redis？", "关键时间点"), ("A Redis lesson.", "Key timestamps")]:
            model.invoke.side_effect = [
                AIMessage(content=json.dumps({"answer": answer, "sources": [{"id": original.id}]})),
                ok,
            ]
            result = reviewed_summary(model, [original], "概括")
            self.assertIn(label, result.brief)
            self.assertIn(answer, result.brief)
            self.assertEqual(result.claims[0]["sources"][0]["quote"], original.text)
        model.invoke.side_effect = [ok]
        path = write_note(
            model,
            "笔记",
            Path(self.enterContext(TemporaryDirectory())),
            "视频",
            "笔记",
            "怎么做",
            [{"start_ms": 0, "excerpt": original.text}],
        )
        text = path.read_text("utf8")
        self.assertIn("笔记", text)
        self.assertIn("怎么做", text)

    def test_titles_ocr_and_demo(self):
        row = SessionVideo(
            uuid4(), "视频标题", 30000, uuid4(), "READY", "READY", 1, 1, None, [[0, 30000]], "LOCAL", True
        )
        ctx = ToolContext(uuid4(), row.id, vision=True)
        ctx.videos = lambda: [row]
        self.assertIn("视频标题", ctx.listing())
        self.assertEqual(ctx.select("视频标题").title, "视频标题")
        frames = next(t for t in build_tools(ctx) if t.name == "get_frames")
        with (
            patch("videomind.core.tools.frame_evidence", return_value=[(0, "画面文字：为什么")]),
            patch.object(ctx, "prepare_frames", return_value=[0]),
        ):
            self.assertIn("画面文字：为什么", frames.invoke({"timestamps": [0]}))
        demo = generate_demo(
            "二分查找",
            model=None,
            cues=[Cue("S0001", 0, 1, "二分查找为什么有效")],
            output_dir=Path(self.enterContext(TemporaryDirectory())),
        )
        self.assertIn("二分查找为什么有效", demo.read_text("utf8"))

    def test_notifications_and_history(self):
        cli = VideoMindCLI.__new__(VideoMindCLI)
        cli.conversation_id = uuid4()
        cli.trace = False
        cli.context = Mock()
        cli.context.return_value.videos.return_value = []
        cli.store = Mock()
        turn = Mock(scope=[], invalidated=False)
        turn.text.return_value = "怎么查询？"
        turn.time.astimezone.return_value = datetime.now(UTC)
        cli.store.turns.return_value = [turn]
        self.assertIn("怎么查询", cli.command("/history"))
        with (
            patch(
                "videomind.cli.app.pending.notices",
                return_value=[(1, "视频", "为什么", "WAITING", None, "这是资料", None)],
            ),
            patch("builtins.print") as output,
        ):
            cli.notifications()
            self.assertEqual(output.call_args.args[0], "【视频】为什么\n这是资料")
