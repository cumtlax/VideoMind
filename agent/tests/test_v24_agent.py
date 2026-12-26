"""v24 单 Agent、工具边界和独立 PostgreSQL 集成验证。"""

import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

import pika
from langchain_core.messages import AIMessage
from videomind.intent import extract_source
from videomind.storage.v24_database import initialize
from videomind.storage.v24_models import SessionVideo
from videomind.storage.v24_repositories import TaskRepository
from videomind.v24_agent import VideoAgent
from videomind.v24_cli import V24CLI
from videomind.v24_tools import V24ToolContext, build_tools
from videomind.worker import VideoWorker
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import TaskMessage

FIXTURE = Path(__file__).parent.resolve() / "fixtures" / "demo.mp4"


def row(title):
    return SessionVideo(
        uuid4(), title, 16000, uuid4(), "READY", "READY", 1, 1, None, [[0, 16000]], "LOCAL", False
    )


def call(tool, **kwargs):
    return AIMessage(content="", tool_calls=[{"id": "call-1", "name": tool, "args": kwargs}])


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = row("缓存"), row("算法")
        self.ctx = V24ToolContext(uuid4(), self.a.id)
        self.ctx.videos = lambda: [self.a, self.b]
        self.tools = {t.name: t for t in build_tools(self.ctx)}
        self.records = self.enterContext(patch("videomind.v24_tools.SegmentRepository.evidence"))
        self.records.return_value = [(uuid4(), "ASR", 3000, 7000, "空值缓存 60 秒。")]

    def test_catalog_and_permissions(self):
        self.assertEqual(
            set(self.tools),
            {"load_video", "search_video", "get_video_content", "get_frames", "create_output"},
        )
        for name, args in [
            ("load_video", {"action": "open"}),
            ("get_video_content", {"video_id": "3"}),
            ("search_video", {"video_ids": ["1", "3"], "query": "a"}),
            ("get_frames", {"timestamps": [0]}),
            ("create_output", {"video_id": str(uuid4()), "type": "demo"}),
        ]:
            with self.assertRaises(ValueError):
                self.tools[name].invoke(args)
        self.records.assert_not_called()

    def test_reading_or_comparing_does_not_switch(self):
        self.tools["load_video"].invoke({"action": "status", "video_id": "2"})
        result = self.tools["search_video"].invoke({"query": "空值", "video_ids": ["1", "2"]})
        self.assertIn(str(self.a.id), result)
        self.assertIn(str(self.b.id), result)
        self.assertEqual(self.ctx.current_video_id, self.a.id)
        self.assertEqual([c.args[1] for c in self.records.call_args_list], [self.a.task_id, self.b.task_id])
        with patch.object(TaskRepository, "select_video") as select:
            self.tools["load_video"].invoke({"action": "switch", "video_id": "算法"})
            select.assert_called_once_with(self.ctx.conversation_id, self.b.id)
            self.assertEqual(self.ctx.current_video_id, self.b.id)

    def test_switch_only_returns_confirmed_selection(self):
        model = Mock()
        model.bind_tools.return_value.invoke.return_value = call(
            "load_video", action="switch", video_id="2", finish=True
        )
        with patch.object(TaskRepository, "select_video"):
            answer = VideoAgent(model, self.ctx).ask("回到第二个视频")
        self.assertEqual(answer, "已切换到 算法。")
        model.bind_tools.return_value.invoke.assert_called_once()

    def test_source_masking(self):
        for source in [str(FIXTURE), "agent/tests/fixtures/demo.mp4"]:
            path, q = extract_source(f'帮我分析 "{source}"，讲了什么？')
            self.assertEqual(Path(path), FIXTURE)
            self.assertNotIn(source, q)
        link, q = extract_source("分析 https://www.bilibili.com/video/BV1xG4y1F7nC/?p=2&spm_id=123，概括一下")
        self.assertTrue(link.endswith("?p=2"))
        self.assertIn("概括", q)

    def test_agent_rejects_fake_sources_and_keeps_verified_reference(self):
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            call("search_video", query="空值"),
            AIMessage(content='{"answer":"错误","sources":[{"id":"S9999"}]}'),
            AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}'),
        ]
        agent = VideoAgent(model, self.ctx)
        self.assertEqual(agent.ask("空值缓存多久？"), "空值缓存 60 秒。")
        self.assertEqual(agent.evidence[0]["start_ms"], 3000)
        self.assertEqual(agent.evidence[0]["video_id"], str(self.a.id))

    def test_outputs(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.ctx.model = Mock()
        self.ctx.model.invoke.return_value = AIMessage(
            content='{"claims":[{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}]}'
        )
        generate = self.tools["create_output"]
        with self.assertRaises(ValueError):
            generate.invoke({"type": "note", "content": "无依据"})
        self.assertIn("60 秒", generate.invoke({"type": "summary"}))
        generate.invoke({"type": "note", "title": "../缓存", "content": "空值缓存 60 秒。"})
        self.ctx.question = "演示二分查找"
        generate.invoke({"type": "demo"})
        note, demo = self.ctx.files
        self.assertEqual(note.parent, Path("outputs/notes").resolve())
        self.assertIn("00:00:03", note.read_text(encoding="utf-8"))
        self.assertIn("<script", demo.read_text(encoding="utf-8"))

    def test_frame_permissions_and_budget(self):
        self.ctx.vision = True
        get = self.tools["get_frames"]
        with self.assertRaises(ValueError):
            get.invoke({"timestamps": [16]})
        with patch(
            "videomind.v24_tools.VideoRepository.get",
            return_value=Mock(source_type="LOCAL", media_path=str(FIXTURE)),
        ):
            get.invoke({"timestamps": [1]})
            self.assertIn("data:image/jpeg", str(self.ctx.images))
            with self.assertRaises(ValueError):
                get.invoke({"timestamps": [2, 3, 4, 5]})


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class StorageIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="videomind_v24_test",
            )
        )
        initialize()
        self.publisher = self.enterContext(patch("videomind.workflow.tasks.TaskPublisher"))
        self.publisher.return_value.submit.side_effect = pika.exceptions.AMQPConnectionError()
        self.session = uuid4().hex
        self.cli = V24CLI(self.session)

    def test_offline_reuse_isolation_and_restart(self):
        self.assertIn("补发", self.cli.register(str(FIXTURE)))
        a = self.cli.context().select()
        self.assertIn("复用", self.cli.register(str(FIXTURE)))
        self.publisher.return_value.submit.assert_called_once()
        another = V24CLI(uuid4().hex)
        another.register(str(FIXTURE))
        for cli in (self.cli, another):
            video = cli.context().select()
            VideoWorkflow().run(FIXTURE, video_id=video.id, task_id=video.task_id)
        ctx = self.cli.context()
        self.assertIn("60 秒", ctx.read(a, "空值"))
        self.assertEqual(ctx.refs["S0001"]["start_ms"], 3000)
        self.assertEqual(ctx.refs["S0001"]["type"], "SUBTITLE")
        self.assertTrue(all(ref["task_id"] == str(a.task_id) for ref in ctx.refs.values()))
        self.assertEqual(len(ctx.refs), len({ref["segment_id"] for ref in ctx.refs.values()}))
        self.assertIn("没有匹配", ctx.read(a, "空值", 8000, 12000))
        self.cli.register(str(FIXTURE.with_suffix(".srt")))
        self.assertEqual(V24CLI(self.session).current_video_id, self.cli.current_video_id)
        self.assertEqual(self.cli.context().select("1").id, a.id)

    def test_url_is_resolved_by_worker_only(self):
        with patch("videomind.video.online.OnlineVideo.metadata") as meta:
            self.cli.register("https://www.bilibili.com/video/BV1xG4y1F7nC")
            meta.assert_not_called()
            video = self.cli.context().select()
            meta.return_value = {"duration": 16, "title": "在线课"}
            from videomind.video.media import read_srt

            with patch(
                "videomind.video.online.OnlineVideo.subtitles",
                return_value=(read_srt(FIXTURE.with_suffix(".srt")), None),
            ) as fetch:
                worker = VideoWorker(queue=Mock())
                body = TaskMessage(video.task_id, 1).body()
                self.assertTrue(worker.process(body))
                self.assertTrue(worker.process(body))
                fetch.assert_called_once()
            self.assertIn("在线课", self.cli.command("/videos"))
            self.assertIn("READY", self.cli.command("/progress"))
