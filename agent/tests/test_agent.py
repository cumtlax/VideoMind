"""单 Agent、工具边界和独立 PostgreSQL 集成验证。"""

import os
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

import pika
from langchain_core.messages import AIMessage
from videomind.cli.app import VideoMindCLI, extract_source
from videomind.context.session import ToolContext
from videomind.context.tokens import ContextBudget
from videomind.core.agent import VideoAgent
from videomind.core.runtime import MeteredModel, Usage
from videomind.core.tools import build_tools
from videomind.storage.database import initialize
from videomind.storage.models import SessionVideo
from videomind.storage.repositories import TaskRepository
from videomind.workflow.pipeline import VideoWorkflow
from videomind.workflow.queue import TaskMessage
from videomind.workflow.worker import VideoWorker

FIXTURE = Path(__file__).parent.resolve() / "fixtures" / "demo.mp4"


def row(title):
    return SessionVideo(
        uuid4(), title, 16000, uuid4(), "READY", "READY", 1, 1, None, [[0, 16000]], "LOCAL", False
    )


def call(tool, **kwargs):
    return AIMessage(content="", tool_calls=[{"id": "call-1", "name": tool, "args": kwargs}])


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "videomind.storage.cache.ROOT",
                Path(self.enterContext(TemporaryDirectory())) / ".videomind",
            )
        )
        self.a, self.b = row("缓存"), row("算法")
        self.ctx = ToolContext(uuid4(), self.a.id)
        self.ctx.videos = lambda: [self.a, self.b]
        self.tools = {t.name: t for t in build_tools(self.ctx)}
        self.records = self.enterContext(patch("videomind.context.session.SegmentRepository.evidence"))
        self.records.return_value = [(uuid4(), "ASR", 3000, 7000, "空值缓存 60 秒。")]

    def test_wait_planning_collects_without_running_tools(self):
        self.ctx.vision = True
        calls = [
            {"name": "load_video", "args": {"action": "switch", "video_id": "2"}},
            {"name": "get_frames", "args": {"timestamps": [1.5, 3]}},
            {"name": "create_output", "args": {"type": "summary"}},
            {"name": "create_output", "args": {"type": "note", "video_id": "1", "content": "草稿"}},
            {"name": "search_video", "args": {"query": "缓存", "video_ids": ["1", "2"], "start_ms": 10}},
        ]
        with (
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"),
            patch.object(TaskRepository, "select_video") as switch,
            patch("videomind.core.tools.frame_evidence") as frames,
            patch("videomind.core.tools.write_note") as note,
            patch("videomind.core.tools.reviewed_summary") as summary,
        ):
            self.ctx.remaining_targets(calls, self.tools)
        for fn in (switch, frames, note, summary, self.records):
            fn.assert_not_called()
        self.assertEqual(self.ctx.current_video_id, self.a.id)
        self.assertEqual(self.ctx.frames_left, 4)
        self.assertFalse(self.ctx.files)
        self.assertFalse(self.ctx.seen)
        self.assertEqual(
            self.ctx.needs[str(self.b.id)],
            [
                {"mode": "range", "start": 1500, "end": 3001},
                {"mode": "full", "start": None, "end": None},
                {"mode": "range", "start": 10, "end": 11},
            ],
        )
        self.assertEqual(
            self.ctx.needs[str(self.a.id)],
            [
                {"mode": "any", "start": None, "end": None},
                {"mode": "range", "start": 10, "end": 11},
            ],
        )

    def test_frame_planning_matches_direct_validation(self):
        self.ctx.vision = True
        args = {"timestamps": [16]}
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"):
            with self.assertRaisesRegex(ValueError, "00:00:16 不在可播放范围"):
                self.ctx.remaining_targets([{"name": "get_frames", "args": args}], self.tools)
            with self.assertRaisesRegex(ValueError, "00:00:16 不在可播放范围"):
                self.tools["get_frames"].invoke(args)
        self.assertFalse(self.ctx.needs)

    def test_multi_target_frame_question_expands_to_neighboring_frames(self):
        self.ctx.vision = True
        with (
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"),
            patch(
                "videomind.core.tools.frame_evidence",
                return_value=[(5.2, "画面一"), (6.0, "画面二"), (6.8, "画面三")],
            ) as evidence,
        ):
            self.ctx.question = "视频中同时出现了三句文字，分别是什么？"
            self.tools["get_frames"].invoke({"timestamps": [6.0], "neighbors": True})
        self.assertEqual(evidence.call_args.args[1], [5.2, 6.0, 6.8])
        self.assertEqual(len(self.ctx.seen), 3)

    def test_neighbors_respect_range_and_quota(self):
        self.ctx.vision = True
        self.ctx.limits = {str(self.a.id): [{"mode": "range", "start": 0, "end": 1200}]}
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"):
            self.assertEqual(self.ctx.prepare_frames(self.a, [0], neighbors=True), [0, 0.8])
            self.ctx.frames_left = 1
            self.assertEqual(self.ctx.prepare_frames(self.a, [1], neighbors=True), [1])
            self.ctx.frames_left = 0
            with self.assertRaisesRegex(ValueError, "剩余 0 帧"):
                self.ctx.prepare_frames(self.a, [1])

    def test_comparison_plan_rejects_duplicates_and_unknown_targets(self):
        from videomind.core.planner import comparison_plan

        for n in (1, 3, False, "2", 2):
            plan = comparison_plan(
                {"comparison": [{"video": 1, "question": "甲"}, {"video": n, "question": "乙"}]},
                [self.a, self.b],
            )
            self.assertEqual(plan, {1: "甲", 2: "乙"} if n == 2 else {})

    def test_frame_memo_scopes_and_retries_missing_samples(self):
        from videomind.core.tools import FrameMemo

        cache = FrameMemo()
        with patch(
            "videomind.core.tools.frame_evidence", side_effect=[[(1, "A")], [(2, "B")], [(1, "C")]]
        ) as call:
            self.assertEqual(cache.read(self.a, [1, 2]), [(1, "A")])
            self.assertEqual(cache.read(self.a, [1, 2]), [(1, "A"), (2, "B")])
            self.assertEqual(cache.read(self.b, [1]), [(1, "C")])
            self.assertEqual([c.args[1] for c in call.call_args_list], [[1, 2], [2], [1]])

    def test_neighbor_reuses_center_without_spending_quota_again(self):
        from videomind.core.tools import FrameMemo

        self.ctx.frame_memo = FrameMemo()
        self.ctx.frames_left = 3
        self.ctx.vision = True
        with (
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"),
            patch("videomind.core.tools.frame_evidence",
                  side_effect=lambda row, times: [(t, str(t)) for t in times]) as frames,
        ):
            tool = self.tools["get_frames"]
            tool.invoke({"timestamps": [6]})
            tool.invoke({"timestamps": [6], "neighbors": True})
            self.assertEqual(self.ctx.frames_left, 0)
            self.assertEqual([x.args[1] for x in frames.call_args_list], [[6], [5.2, 6.8]])
            tool.invoke({"timestamps": [6]})
            self.assertEqual(frames.call_count, 2)
            with self.assertRaisesRegex(ValueError, "剩余 0 帧"):
                tool.invoke({"timestamps": [7]})

    def test_frame_telemetry_reports_budget_without_contacting_provider(self):
        from videomind.core.telemetry import record_steps, tool_progress

        self.ctx.vision = True
        self.ctx.frames_left = 0
        with (
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"),
            record_steps(self.ctx.steps),
            self.assertRaises(ValueError),
            tool_progress("a", "get_frames", None, self.ctx),
        ):
            self.tools["get_frames"].invoke({"timestamps": [2]})
        last = self.ctx.steps[-1]
        self.assertEqual(last["sampled_ms"], [])
        self.assertIn("剩余 0 帧", last["reason"])

    def test_parallel_usage_limit_is_shared(self):
        from concurrent.futures import ThreadPoolExecutor

        client = Mock()
        client.invoke.return_value = AIMessage(
            content="hello", usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
        )
        usage = Usage(7)

        def invoke(_):
            try:
                MeteredModel(client, usage).invoke([])
            except ValueError:
                return False
            return True

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sum(pool.map(invoke, range(20))), 7)
        self.assertEqual((usage.calls, usage.inputs, usage.outputs), (7, 49, 21))

    def test_catalog_and_permissions(self):
        self.assertEqual(
            set(self.tools),
            {"load_video", "search_video", "get_video_content", "get_frames", "create_output", "create_visualization"},
        )
        for name, args in [
            ("load_video", {"action": "open"}),
            ("get_video_content", {"video_id": "3"}),
            ("search_video", {"video_ids": ["1", "3"], "query": "a"}),
            ("get_frames", {"timestamps": [0]}),
            ("create_output", {"video_id": str(uuid4()), "type": "summary"}),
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
        self.assertEqual(
            [c.args[1] for c in self.records.call_args_list], [self.a.task_id, self.b.task_id]
        )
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
        link, q = extract_source(
            "分析 https://www.bilibili.com/video/BV1xG4y1F7nC/?p=2&spm_id=123，概括一下"
        )
        self.assertTrue(link.endswith("?p=2"))
        self.assertIn("概括", q)

    def test_agent_rejects_fake_sources_and_keeps_verified_reference(self):
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            call("search_video", query="空值"),
            AIMessage(content='{"answer":"错误","sources":[{"id":"S9999"}]}'),
            AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}'),
        ]
        model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
        agent = VideoAgent(model, self.ctx)
        self.assertEqual(agent.ask("空值缓存多久？"), "空值缓存 60 秒。")
        self.assertEqual(agent.evidence[0]["start_ms"], 3000)
        self.assertEqual(agent.evidence[0]["video_id"], str(self.a.id))

    def test_batch_summary(self):
        self.ctx.output_dir = Path(self.enterContext(TemporaryDirectory()))
        # 通过预算强制分两批，避免依赖旧的字符阈值。
        self.enterContext(patch("videomind.storage.cache.ROOT", self.ctx.output_dir / "cache"))
        fake = Mock()
        self.ctx.model = MeteredModel(fake, Usage(), ContextBudget(5500))
        self.records.return_value = [
            (uuid4(), "SUBTITLE", i * 1000, (i + 1) * 1000, "缓存" * 400) for i in range(16)
        ]
        fake.invoke.side_effect = [
            AIMessage(content='{"answer":"缓存","sources":[{"id":"S0001"}]}'),
            AIMessage(content='{"answer":"缓存","sources":[{"id":"S0009"}]}'),
            AIMessage(content='{"answer":"缓存","sources":[{"id":"S0001"},{"id":"S0009"}]}'),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        generate = self.tools["create_output"]
        self.assertEqual(set(generate.args["type"]["enum"]), {"summary", "note"})
        self.assertEqual(
            generate.invoke({"type": "summary"}),
            "## 缓存\n\n缓存\n\n> **关键时间点**  `00:00:00`",
        )
        self.assertEqual({ref["start_ms"] for ref in self.ctx.refs.values()}, {0, 8000})
        self.assertFalse(self.ctx.files)

    def test_compact_summary_keeps_references_without_header(self):
        self.ctx.model = Mock()
        self.ctx.model.invoke.side_effect = [
            AIMessage(content='{"answer":"空值缓存。","sources":[{"id":"S0001"}]}'),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        result = self.tools["create_output"].invoke({"type": "summary", "compact": True})
        self.assertEqual(result, "空值缓存。")
        self.assertTrue(self.ctx.output_keys)

    def test_outputs(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.ctx.model = Mock()
        self.ctx.model.invoke.side_effect = [
            AIMessage(content='{"claims":[{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}]}'),
            AIMessage(content='{"verdict":"supported"}'),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        generate = self.tools["create_output"]
        with self.assertRaises(ValueError):
            generate.invoke({"type": "note", "content": "无依据"})
        self.assertIn("60 秒", generate.invoke({"type": "summary"}))
        generate.invoke({"type": "note", "title": "../缓存", "content": "空值缓存 60 秒。"})
        (note,) = self.ctx.files
        self.assertEqual(note.parent, Path("outputs/notes").resolve())
        self.assertIn("00:00:03", note.read_text(encoding="utf-8"))

    def test_frame_permissions_and_budget(self):
        self.ctx.vision = True
        get = self.tools["get_frames"]
        self.enterContext(patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="false"))
        with self.assertRaisesRegex(ValueError, "DASHSCOPE_VISION_ENABLED"):
            get.invoke({"timestamps": [1]})
        os.environ["DASHSCOPE_VISION_ENABLED"] = "true"
        vision = self.enterContext(patch("videomind.video.vision.AliyunVisionClient")).return_value
        vision.describe.return_value = "键盘"
        vision.ocr.return_value = ""
        self.enterContext(
            patch("videomind.storage.repositories.SegmentRepository.part_for_time", return_value=None)
        )
        with self.assertRaisesRegex(ValueError, "00:00:16 不在可播放范围"):
            get.invoke({"timestamps": [16]})
        with patch(
            "videomind.storage.repositories.VideoRepository.get",
            return_value=Mock(source_type="LOCAL", media_path=str(FIXTURE)),
        ):
            result = get.invoke({"timestamps": [1]})
            self.assertIn("键盘", result)
            self.assertIn("未识别到文字", result)
            with self.assertRaises(ValueError):
                get.invoke({"timestamps": [2, 3, 4, 5]})


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class StorageIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "videomind.storage.cache.ROOT",
                Path(self.enterContext(TemporaryDirectory())) / ".videomind",
            )
        )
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
        self.cli = VideoMindCLI(self.session)
        self.chat = self.cli.chat

    def test_offline_reuse_isolation_and_restart(self):
        self.assertIn("补发", self.chat.register(str(FIXTURE)))
        a = self.chat.context().select()
        self.assertIn("复用", self.chat.register(str(FIXTURE)))
        self.publisher.return_value.submit.assert_called_once()
        another = VideoMindCLI(uuid4().hex).chat
        another.register(str(FIXTURE))
        for chat in (self.chat, another):
            video = chat.context().select()
            VideoWorkflow().run(FIXTURE, video_id=video.id, task_id=video.task_id)
        ctx = self.chat.context()
        self.assertIn("60 秒", ctx.read(a, "空值"))
        self.assertEqual(ctx.refs["S0001"]["start_ms"], 3000)
        self.assertEqual(ctx.refs["S0001"]["type"], "SUBTITLE")
        self.assertTrue(all(ref["task_id"] == str(a.task_id) for ref in ctx.refs.values()))
        self.assertEqual(len(ctx.refs), len({ref["segment_id"] for ref in ctx.refs.values()}))
        self.assertIn("没有匹配", ctx.read(a, "空值", 8000, 12000))
        self.chat.register(str(FIXTURE.with_suffix(".srt")))
        self.assertEqual(VideoMindCLI(self.session).chat.current_video_id, self.chat.current_video_id)
        self.assertEqual(self.chat.context().select("1").id, a.id)

    def test_frame_round_trip_text_only_and_reuse(self):
        self.enterContext(
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true", DASHSCOPE_API_KEY="fake")
        )
        client = self.enterContext(patch("videomind.video.vision.OpenAI")).return_value
        api = client.with_options.return_value.chat.completions.create

        def response(**kwargs):
            # 两路调用的先后顺序不固定，按请求用途返回数据。
            prompt = kwargs["messages"][0]["content"][0]["text"]
            text = "Enter" if "识别图片中可见" in prompt else "键盘"
            return Mock(choices=[Mock(message=Mock(content=text))])

        api.side_effect = response
        self.chat.register(str(FIXTURE))
        row = self.chat.context().select()
        VideoWorkflow().run(FIXTURE, video_id=row.id, task_id=row.task_id)
        self.chat.vision = True
        for _ in range(2):
            model = Mock()
            invoke = model.bind_tools.return_value.invoke
            invoke.side_effect = [
                call("get_frames", timestamps=[1]),
                AIMessage(content='{"answer":"键盘","sources":[{"id":"F1"}]}'),
            ]
            model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
            agent = VideoAgent(model, self.chat.context())
            self.assertEqual(agent.ask("画面有什么？"), "键盘")
            self.assertEqual(agent.evidence[0]["start_ms"], 1000)
            messages = invoke.call_args.args[0]
            self.assertTrue(all(isinstance(m.content, str) for m in messages))
            self.assertNotIn("data:image", str(messages))
            self.assertTrue(any("Enter" in m.content and "键盘" in m.content for m in messages))
        client.with_options.assert_called_with(timeout=35, max_retries=0)
        self.assertEqual(api.call_count, 2)
        self.assertIn("data:image/jpeg", str(api.call_args.kwargs["messages"]))
        for kind in ("OCR", "FRAME_DESCRIPTION"):
            ctx = self.chat.context()
            ctx.read(row, segment_type=kind)
            self.assertEqual(len(ctx.refs), 1)

    def test_url_is_resolved_by_worker_only(self):
        with patch("videomind.video.online.OnlineVideo.metadata") as meta:
            self.chat.register("https://www.bilibili.com/video/BV1xG4y1F7nC")
            meta.assert_not_called()
            video = self.chat.context().select()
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
