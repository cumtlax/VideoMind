"""答卷只读输入、真实 Agent 调用链跟踪以及故障恢复回归。"""

import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.rag.hybrid import SearchResult
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.telemetry import capture, measure, retrieval
from videomind.service import ChatReply, ChatService
from videomind.storage.database import initialize, use_database
from videomind.storage.models import SessionVideo
from videomind.storage.repositories import TaskRepository
from videomind.workflow.pipeline import VideoWorkflow

from evaluation.runner import (
    ask,
    paper,
    solve,
    stage_costs,
    unfinished,
    usage,
    write_reports,
)
from evaluation.sources import Video
from evaluation.workspace import attach


def reply(text):
    return AIMessage(
        content=text, usage_metadata={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}
    )


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.row = {"id": "demo", "video_ids": ["01"], "questions": ["缓存多久？", "为什么？"]}

    def test_blind_input_and_duplicate_ids(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"videos": {"01": {}}, "cases": 1}))
        path = self.root / "paper.jsonl"
        path.write_text(json.dumps(self.row))
        self.assertEqual(paper(self.root)[0], [dict(self.row, number=1)])
        for bad in [
            dict(self.row, reference_answer="60 秒"),
            dict(self.row, video_ids=["02"]),
            dict(self.row, questions=[]),
            dict(self.row, id="../bad"),
        ]:
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                paper(self.root)
        path.write_text((json.dumps(self.row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "第 2 题"):
            paper(self.root)

    def test_model_usage_failure_and_missing_usage(self):
        fake = Mock()
        fake.invoke.side_effect = [reply("hello"), AIMessage(content="hi"), TimeoutError("secret")]
        m = MeteredModel(fake, Usage())
        with capture() as events:
            m.invoke([])
            m.invoke([])
            with self.assertRaises(TimeoutError):
                m.invoke([])
        self.assertEqual(usage(events)["model_calls"], 3)
        self.assertEqual(usage(events)["unmetered_calls"], 2)
        self.assertEqual(usage(events)["total_tokens"], 10)
        self.assertNotIn("secret", str(events))

    def test_stage_costs_preserve_unmetered_calls_and_exclude_vision(self):
        result = stage_costs(
            [
                {
                    "kind": "model",
                    "stage": "plan",
                    "elapsed_ms": 5,
                    "fast": True,
                    "input_tokens": 7,
                    "output_tokens": 3,
                    "reasoning_tokens": 2,
                    "cached_tokens": 3,
                },
                {"kind": "model", "stage": "plan", "status": "error", "elapsed_ms": 8},
                {"kind": "model", "input_tokens": 11, "output_tokens": 2},
                {"kind": "vision", "input_tokens": 100, "output_tokens": 22},
            ]
        )
        self.assertEqual(set(result), {"plan", "unknown"})
        phase = result["plan"]
        self.assertEqual((phase["elapsed_ms"], phase["total_tokens"], phase["errors"]), (13, 10, 1))
        self.assertEqual(
            (phase["unmetered_calls"], phase["fast_calls"], phase["cached_tokens"]), (1, 1, 3)
        )

    def test_audit_fast_mode_is_scoped_and_no_prompt_is_logged(self):
        from langchain_core.messages import HumanMessage
        from videomind.runtime.model import invoke_at

        client = Mock(
            model_name="qwen4-max", openai_api_base="https://dashscope.aliyuncs.com", extra_body=None
        )
        client.invoke.return_value = reply("private response")
        traced = []
        model = MeteredModel(client, Usage())
        model.context.trace = lambda *args: traced.append(str(args))
        with capture() as events:
            for key in ("intent", "evidence_review", "respond"):
                invoke_at(model, key, [HumanMessage(content="private request")])
            client.openai_api_base = "https://dashscope.aliyuncs.com.example.invalid"
            invoke_at(model, "intent", [])
        self.assertEqual([e["fast"] for e in events], [True, False, False, False])
        self.assertEqual([e["stage"] for e in events], ["intent", "evidence_review", "respond", "intent"])
        self.assertNotIn("private", str(events) + str(traced))
        self.assertEqual(
            client.invoke.call_args_list[0].kwargs["extra_body"]["enable_thinking"], False
        )
        self.assertEqual(client.invoke.call_args_list[-1].kwargs, {"timeout": 15, "temperature": 0})

    def test_concurrent_trace_isolation(self):
        def call(q):
            with capture() as events, measure("tool", call_id=q, name="search_video"):
                retrieval("id", q, 0, None, "", [], SearchResult([], "empty", {}))
            return events

        with ThreadPoolExecutor(3) as executor:
            results = list(executor.map(call, ["A", "B", "C"]))
        self.assertEqual([r[1]["call_id"] for r in results], ["A", "B", "C"])
        self.assertTrue(all(len(r) == 2 for r in results))
        with measure("tool") as event:
            self.assertIsNone(event)

    def test_real_tool_call_and_rank_windows(self):
        row = SessionVideo(
            uuid4(), "fixture", 20000, uuid4(), "READY", "READY", None, "LOCAL", True
        )
        ctx = ToolContext(uuid4(), row.id)
        ctx.videos = lambda: [row]
        fake = Mock()
        fake.bind_tools.return_value.invoke.side_effect = [
            AIMessage(
                content="", tool_calls=[{"name": "search_video", "id": "abc", "args": {"query": "缓存"}}]
            ),
            reply('{"answer":"缓存60秒。","sources":[{"id":"S0001"}]}'),
        ]
        fake.invoke.return_value = reply('{"verdict":"supported"}')
        agent = VideoAgent(MeteredModel(fake, Usage()), ctx)
        sid = uuid4()
        rows = [(sid, "ASR", 3000, 7000, "缓存60秒。")]
        with (
            patch("videomind.context.session.SegmentRepository.evidence", return_value=rows),
            patch(
                "videomind.context.session.search",
                return_value=SearchResult(rows, "hybrid", {"BM25": [sid]}),
            ),
            capture() as events,
        ):
            self.assertEqual(agent.ask("缓存多久？"), "缓存60秒。")
        tool = next(r for r in events if r["kind"] == "tool")
        result = next(r for r in events if r["kind"] == "retrieval")
        self.assertEqual(tool["args"], {"query": "缓存"})
        self.assertEqual(result["call_id"], tool["call_id"])
        self.assertEqual(result["candidate_windows"][str(sid)], [3000, 7000])
        self.assertEqual(result["hits"][0]["text"], "缓存60秒。")
        self.assertEqual(tool["refs"]["S0001"]["segment_id"], str(sid))
        self.assertEqual(usage(events)["total_tokens"], 10)
        fake.invoke.assert_not_called()

    def test_multiturn_report_and_refusal(self):
        chat = Mock()

        def run(q):
            with measure("model") as event:
                event.update(input_tokens=10, output_tokens=3)
            answer = "当前证据不足，无法确认。"
            return ChatReply(uuid4(), answer, Usage())

        chat.ask.side_effect = run
        case = solve(dict(self.row, number=1), chat)
        self.assertEqual([t["question"] for t in case["turns"]], self.row["questions"])
        self.assertEqual(case["usage"]["total_tokens"], 26)
        (self.root / "cases").mkdir()
        (self.root / "cases" / "0001-demo.json").write_text(json.dumps(case))
        summary = write_reports(self.root)
        self.assertEqual(summary["outcomes"], {"abstained": 2})
        self.assertEqual(summary["statuses"], {"returned": 1})
        self.assertTrue((self.root / "answers.jsonl").is_file())

    def test_resume_checks_turns_and_retries_incomplete_case(self):
        row = dict(self.row, number=1)
        folder = self.root / "cases"
        folder.mkdir()
        file = folder / "0001-demo.json"
        state = {"id": "demo", "video_ids": ["01"], "status": "returned", "turns": []}
        self.assertEqual(unfinished(self.root, [row]), [row])
        for q in self.row["questions"]:
            self.assertEqual(unfinished(self.root, [row]), [row])
            state["turns"].append({"question": q, "status": "returned"})
            file.write_text(json.dumps(state))
        self.assertEqual(unfinished(self.root, [row]), [])
        state["status"] = "error"
        file.write_text(json.dumps(state))
        self.assertEqual(unfinished(self.root, [row]), [row])
        with self.assertRaises(ValueError):
            unfinished(self.root, [])

    def test_vision_and_text_tokens_are_added_once(self):
        calls = [
            {"kind": "vision", "input_tokens": 28, "output_tokens": 2},
            {"kind": "model", "input_tokens": 4, "output_tokens": 6},
        ]
        totals = usage([*calls, {"kind": "vision"}, {"kind": "tool"}])
        self.assertEqual(totals["total_tokens"], 40)
        self.assertEqual(totals["vision_calls"], 2)
        self.assertEqual(totals["unmetered_calls"], 1)

    def test_uses_evidence_from_this_reply_without_reading_latest_history(self):
        chat = Mock(spec=["ask"])
        refs = [{"video_id": str(uuid4()), "start_ms": 3000}]
        chat.ask.return_value = ChatReply(uuid4(), "60 秒", Usage(), evidence=refs)
        turn = ask(chat, "缓存多久？")
        self.assertEqual(turn["status"], "returned")
        self.assertEqual(turn["outcome"], "cited")
        self.assertEqual(turn["evidence"], refs)

    def test_failed_turn_stops_followup(self):
        chat = Mock()
        chat.ask.side_effect = TimeoutError("sensitive")
        case = solve(dict(self.row, number=1), chat)
        chat.ask.assert_called_once()
        self.assertEqual(case["status"], "error")
        self.assertNotIn("sensitive", str(case))
        chat.ask.side_effect = None
        chat.ask.return_value = ChatReply(uuid4(), "waiting", Usage(), wait_status="WAITING_FOR_VIDEO")
        self.assertEqual(ask(chat, "test")["status"], "pending")


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class SnapshotTests(unittest.TestCase):
    def test_task_and_memory_isolation(self):
        self.enterContext(use_database(os.environ["VIDEOMIND_TEST_DSN"]))
        initialize()
        chat = ChatService.open("evaluation", "fixture-" + uuid4().hex)
        path = Path(__file__).resolve().parent / "fixtures" / "demo.srt"
        vid, tid, _ = TaskRepository().register(chat.conversation_id, str(path), "LOCAL", "demo", "exam")
        VideoWorkflow(indexer=False).run(path, video_id=vid, task_id=tid)
        row = chat.context().videos()[0]
        video = Video("01", path, 16000, {}, "SUBTITLE")
        from videomind.storage.repositories import SegmentRepository

        ids = []
        for _ in range(2):
            test = ChatService.open("evaluation", "exam-" + uuid4().hex)
            attach(test, video, row)
            task = test.context().select().task_id
            rows = SegmentRepository().transcript(test.conversation_id, task)
            self.assertEqual(len(rows), 4)
            self.assertNotEqual(task, tid)
            self.assertFalse(SegmentRepository().transcript(chat.conversation_id, task))
            self.assertFalse(test.store.turns())
            ids.append(rows[0][0])
        self.assertNotEqual(*ids)
