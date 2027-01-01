"""阶段 7。使用真实 PostgreSQL 和可控模型，模拟分段完成、进程退出和重投。"""

import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.service import ChatService
from videomind.storage import pending
from videomind.storage.database import initialize
from videomind.storage.repositories import (
    PartRepository,
    SegmentRepository,
    TaskRepository,
)
from videomind.workflow import resume
from videomind.workflow.coverage import covered


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": "call", "name": name, "args": args}])


class CoverageTests(unittest.TestCase):
    def test_only_retry_explicit_short_rejections(self):
        import httpx
        from openai import APIStatusError

        request = httpx.Request("POST", "https://example.invalid")
        for status, delay, expected in [(429, "8", 8), (503, "0", 3), (429, "120", None),
                                        (400, "1", None), (403, "2", None)]:
            response = httpx.Response(status, request=request, headers={"Retry-After": delay})
            err = APIStatusError("busy", response=response, body=None)
            self.assertEqual(resume._retry_delay(err), expected)
        self.assertIsNone(resume._retry_delay(TimeoutError()))

    def test_gap_and_adjacent(self):
        self.assertFalse(covered([[0, 2000], [3000, 6000]], 1000, 5000))
        self.assertTrue(covered([[2000, 5000], [0, 2000]], 1000, 5000))


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class PendingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="pending_" + uuid4().hex,
            )
        )
        initialize()
        self.chat = ChatService.open(uuid4().hex, "测试")
        self.session = self.chat.conversation_id
        self.repo = TaskRepository()
        self.video, self.task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "缓存", "demo")
        self.chat.current_video_id = self.video
        self.chat.model = Mock()
        self.chat.model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
        self.invoke = self.chat.model.bind_tools.return_value.invoke
        self.start = call("get_video_content", start_ms=0, end_ms=10000)
        self.end = call("get_video_content", start_ms=90000, end_ms=100000)
        self.reply = AIMessage(content='{"answer":"空值缓存 60 秒。","sources":[{"id":"S0001"}]}')
        self.part(0)

    def results(self):
        from psycopg.rows import dict_row
        from videomind.storage.database import connection

        with connection() as db, db.cursor(row_factory=dict_row) as cur:
            return cur.execute("""SELECT q.turn_id, q.status, q.reply_error, a.content,
                a.artifacts->-1->'usage' AS usage
                FROM messages q LEFT JOIN messages a ON a.conversation_id=q.conversation_id
                AND a.turn_id=q.turn_id AND a.role='ASSISTANT'
                WHERE q.conversation_id=%s AND q.role='USER' AND q.request_key IS NOT NULL
                AND q.status IN ('COMPLETED','FAILED') ORDER BY q.created_at""", (self.session,)).fetchall()

    def part(self, n, text="空值缓存 60 秒。"):
        part = PartRepository().create(self.task, self.video, n, n * 90000, (n + 1) * 90000, status="READY")
        SegmentRepository().create(
            self.video,
            "SUBTITLE",
            n * 90000,
            n * 90000 + 9000,
            text,
            part_id=part,
        )
        self.repo.update(self.task, status="PARTIAL", total_parts=3, completed_parts=n + 1)

    def queue(self):
        self.invoke.side_effect = [self.end]
        return self.chat.ask("90 到 100 秒讲了什么").text

    def test_resume_restores_trace_after_new_request(self):
        from videomind.runtime.observability import trace, trace_id

        with trace() as identifier:
            self.queue()
        req, = pending.waiting()
        self.assertEqual(req.spec["trace_id"], identifier)
        self.part(1)
        observed=[]
        def responder(_):
            observed.append(trace_id())
            return ("done", [], [])
        with trace() as unrelated:
            resume.scan(responder)
            self.assertEqual(trace_id(),unrelated)
        self.assertEqual(observed,[identifier])

    def test_split_questions_resume_in_one_turn(self):
        self.invoke.side_effect = [self.start, self.reply, self.end]
        question = "1. 开头讲什么？2. 90 到 100 秒讲什么？"
        waiting = self.chat.ask(question)
        self.assertEqual(waiting.wait_status, "WAITING_FOR_VIDEO")
        request, = pending.waiting()
        self.assertEqual(len(request.spec["needs"][str(self.video)]), 2)
        self.part(1)
        self.invoke.side_effect = [self.start, self.reply, self.end, self.reply]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        turn, = self.chat.store.turns()
        self.assertEqual(turn.question, question)
        self.assertIn("1. 空值缓存", turn.answer)
        self.assertIn("2. 空值缓存", turn.answer)
        self.assertEqual([ref["item"] for ref in turn.evidence], [1, 2])

    def test_visualization_resumes_on_original_video(self):
        from videomind.storage.database import connection

        self.invoke.side_effect = [self.end]
        reply = self.chat.ask("根据90秒之后的讲解，演示全排列")
        self.assertEqual(reply.wait_status, "WAITING_FOR_VIDEO")
        self.part(1, "全排列使用 used 数组，输入 [1,2,3]。")
        self.repo.register(self.session, str(uuid4()), "LOCAL", "另一个视频", "test")
        self.invoke.side_effect = [
            self.end,
            call("extract_example", algorithm="permutations", variant="used_array", nums=[1,2,3], source_ids=["S0001"]),
            call("create_visualization", candidate_id="C1"),
            AIMessage(content="全排列已生成。"),
        ]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        turn, = self.chat.history()
        self.assertEqual(turn.id, reply.turn_id)
        self.assertEqual(turn.evidence[0]["video_id"], str(self.video))
        self.assertIn("全排列", turn.answer)
        with connection() as db:
            artifacts, = db.execute(
                "SELECT artifacts FROM messages WHERE turn_id=%s AND role='ASSISTANT'", (turn.id,)
            ).fetchone()
        from videomind.storage.learning import drafts_from_artifacts, visualization_detail
        demo, = drafts_from_artifacts(artifacts)
        detail = visualization_detail(demo["id"], 1)
        self.assertEqual(detail["spec"]["input"]["nums"], [1,2,3])
        self.assertEqual(len(detail["result"]), 6)

    def test_usage_includes_tools_review_and_resets(self):
        self.chat.trace = lambda *parts: print(*parts, file=sys.stderr)
        self.start.usage_metadata = {"input_tokens":1000,"output_tokens":12,"total_tokens":1012}
        self.reply.response_metadata = {"token_usage":{"prompt_tokens":200,"completion_tokens":21}}
        self.chat.model.invoke.return_value.usage_metadata = {"input_tokens":50,"output_tokens":3,"total_tokens":53}
        planned = AIMessage(content='{"mode":"standard"}',
                            usage_metadata={"input_tokens": 40, "output_tokens": 4, "total_tokens": 44})
        self.chat.model.invoke.side_effect = [planned, self.chat.model.invoke.return_value,
                                              AIMessage(content='{"mode":"standard"}')]
        self.invoke.side_effect = [self.start,self.reply,self.end]
        with redirect_stderr(StringIO()) as log:
            answer = self.chat.ask("前十秒讲了什么").text
            self.chat.ask("后面呢")
        self.assertNotIn("主模型调用",answer)
        self.assertNotIn("主模型调用", str(self.chat.history()))
        first, second = [line for line in log.getvalue().splitlines() if "[本轮]" in line]
        self.assertIn("主模型调用 4/",first)
        self.assertIn("输入 1,290 · 输出 40 · 合计 1,330 tokens",first)
        self.assertIn("未收到 Token 用量",second)
        self.assertNotIn("1,330",second)

    def test_review_receives_only_previous_question_in_scope(self):
        self.chat.store.save(self.video, "先前的疑问", "更早的旧回答", [])
        self.chat.store.save(self.video, "刚才问了哪个功能", "上轮推断", [])
        other, _, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "另一个", "demo")
        self.chat.store.save(other, "别的视频问题", "其他结论", [])
        self.invoke.side_effect = [self.start, self.reply]
        self.chat.ask("它持续多久")
        payload = self.chat.model.invoke.call_args.args[0][-1].content
        self.assertIn("刚才问了哪个功能", payload)
        self.assertNotIn("别的视频问题", payload)
        self.assertNotIn("先前的疑问", payload)
        self.assertNotIn("上轮推断", payload)

    def test_no_trace_by_default(self):
        self.invoke.side_effect = [self.start,self.reply]
        with redirect_stderr(StringIO()) as log:
            self.chat.ask("前十秒讲了什么")
        self.assertNotIn("主模型调用",log.getvalue())

    def test_trace_failure_reports_only_known_usage(self):
        self.chat.trace = lambda *parts: print(*parts, file=sys.stderr)
        self.start.usage_metadata={"input_tokens":15,"output_tokens":2,"total_tokens":17}
        self.invoke.side_effect=[self.start,TimeoutError("timeout")]
        with redirect_stderr(StringIO()) as log,self.assertRaises(TimeoutError):
            self.chat.ask("前十秒讲了什么")
        self.assertIn("仅统计已返回用量的 1/3 次",log.getvalue())
        self.assertIn("合计 17 tokens",log.getvalue())

    def test_background_usage_delivered_once_after_restart(self):
        self.chat.trace = lambda *parts: print(*parts, file=sys.stderr)
        with redirect_stderr(StringIO()):
            self.queue()
        self.part(1)
        self.invoke.side_effect=[self.end,self.reply]
        for reply in (self.end,self.reply,self.chat.model.invoke.return_value):
            reply.usage_metadata={"input_tokens":10,"output_tokens":1,"total_tokens":11}
        resume.scan(lambda req:resume.answer(req,lambda:self.chat.model))
        restarted = ChatService(self.session)
        turn, = restarted.history()
        self.assertIn("60 秒", turn.answer)
        self.assertNotIn("tokens", turn.answer)
        result, = self.results()
        self.assertEqual(result["turn_id"], turn.id)
        usage = result["usage"]
        self.assertEqual(usage["inputs"] + usage["outputs"], 33)

    def test_partial_and_resume_in_original_session(self):
        self.invoke.side_effect = [self.start, self.reply]
        answer = self.chat.ask("前十秒讲了什么").text
        self.assertIn("60 秒", answer)
        self.assertIn("仅依据", answer)
        self.assertIn("问题已保存", self.queue())
        self.assertIn("无需重复", self.queue())
        self.assertEqual(len(pending.waiting()), 1)
        model = Mock()
        model.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
        model.bind_tools.return_value.invoke.side_effect = [self.end, self.reply]

        def respond(req):
            return resume.answer(req, lambda: model)

        resume.scan(respond)
        model.bind_tools.assert_not_called()
        other, _, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "其他", "new")
        self.part(1)
        resume.scan(respond)
        resume.scan(respond)
        model.bind_tools.assert_called_once()
        restarted = ChatService(self.session)
        self.assertEqual(restarted.current_video_id, other)
        turns = restarted.store.turns([self.video])
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[-1].evidence[0]["start_ms"], 90000)
        self.assertEqual(len(self.results()), 1)

    def test_full_wait_restart_and_clear(self):
        self.invoke.side_effect = [call("create_output", type="summary")]
        self.assertIn("自动回答", self.chat.ask("概括整段视频").text)
        responder = Mock()
        resume.scan(responder)
        responder.assert_not_called()
        req = pending.waiting()[0]
        self.assertTrue(pending.claim(req))
        self.assertFalse(pending.claim(req))
        pending.recover()
        self.assertTrue(pending.claim(req))
        self.chat.store.clear(self.chat.store.version())
        self.assertFalse(pending.finish(req, "迟到的结果"))
        self.assertFalse(self.chat.store.turns())

    def test_only_latest_claim_can_publish_after_takeover(self):
        self.queue()
        old = pending.waiting()[0]
        self.assertTrue(pending.claim(old))
        pending.recover()
        current = pending.waiting()[0]
        self.assertTrue(pending.claim(current))
        self.assertGreater(current.claimed_at, old.claimed_at)
        self.assertFalse(pending.finish(old, "旧线程迟到的回答"))
        self.assertFalse(pending.finish(old, error="旧线程迟到的错误"))
        self.assertTrue(pending.finish(current, "新线程的回答"))
        self.assertEqual([t.answer for t in self.chat.history()], ["新线程的回答"])

    def test_upload_plans_once_on_ready_and_recovers_rejected_summary(self):
        from videomind.generation.overview import SummaryValidationError

        video, task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "原片", "demo")
        self.chat.current_video_id = video
        self.chat.submitted_task = task
        turn = self.chat.ask("概括视频并给我两个值得回看的时间点")
        self.assertEqual(turn.wait_status, "WAITING_FOR_VIDEO")
        self.chat.model.invoke.assert_not_called()
        self.repo.register(self.session, str(uuid4()), "LOCAL", "后来的视频", "demo")
        self.video, self.task = video, task
        self.part(0)
        self.part(1)
        self.repo.update(task, status="READY", total_parts=2, completed_parts=2)
        self.chat.model.invoke.side_effect = [
            AIMessage(content='{"mode":"summary"}'),
            AIMessage(content='{"claims":[{"answer":"空值缓存。","sources":[{"id":"S0001"}]},'
                              '{"answer":"空值缓存持续60秒。","sources":[{"id":"S0002"}]}]}'),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        with patch("videomind.core.tools.reviewed_summary", side_effect=SummaryValidationError()):
            resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        resume.scan(Mock(side_effect=AssertionError("重复领取")))
        notice, = self.results()
        self.assertEqual((notice["turn_id"], notice["status"]), (turn.turn_id, "COMPLETED"))
        self.assertIn("00:01:30", notice["content"])
        self.assertIn("00:00:00", notice["content"])
        self.assertEqual(len(self.chat.history()), 1)

    def test_ordered_resume_is_scoped_verified_and_written_once(self):
        video, task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "旅行", "demo")
        self.chat.current_video_id = video
        self.chat.submitted_task = task
        turn = self.chat.ask("按时间顺序整理博主实际去过的地方。")
        self.assertEqual(turn.wait_status, "WAITING_FOR_VIDEO")
        self.repo.register(self.session, str(uuid4()), "LOCAL", "另一部视频", "demo")
        for n, text in enumerate(("先到开元寺。", "随后去钟楼。")):
            part = PartRepository().create(task, video, n, n*90000, (n+1)*90000, status="READY")
            SegmentRepository().create(video, "SUBTITLE", n*90000, n*90000+9000, text, part_id=part)
        self.repo.update(task, status="READY", total_parts=2, completed_parts=2)
        self.chat.model.invoke.side_effect = [
            AIMessage(content='{"mode":"summary","timeline":true,"basis":"video"}'),
            AIMessage(content='{"claims":[{"answer":"随后去钟楼。","sources":[{"id":"S0002"}]},'
                              '{"answer":"未发生的计划。","sources":[{"id":"S9999"}]},'
                              '{"answer":"先到开元寺。","sources":[{"id":"S0001"}]}]}'),
            AIMessage(content='{"verdict":"supported"}'),
        ]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        resume.scan(Mock(side_effect=AssertionError("重复续答")))
        result, = self.results()
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["turn_id"], turn.turn_id)
        self.assertLess(result["content"].index("开元寺"), result["content"].index("钟楼"))
        self.assertNotIn("未发生", result["content"])
        self.assertIn("仅列出已核实", result["content"])
        self.assertEqual(result["usage"]["calls"], 3)

    def test_foreground_and_resume_share_budget(self):
        with patch.dict(os.environ, VIDEOMIND_MAX_CALLS="8"):
            self.queue()
        request, = pending.waiting()
        prior = request.spec["prior_usage"]
        self.assertGreater(prior["calls"], 0)
        self.assertEqual(prior["limit"], 8)
        self.part(1)
        self.invoke.side_effect = [self.end, self.reply]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        result, = self.results()
        self.assertEqual(result["usage"]["calls"], prior["calls"] + 3)
        self.assertEqual(result["usage"]["limit"], 8)
        self.assertGreaterEqual(result["usage"]["duration_ms"], prior["duration_ms"])

    def test_transient_failure_resumes_once_after_restart(self):
        from videomind.runtime.resources import CapacityTimeout
        from videomind.storage.database import connection

        self.queue()
        self.part(1)
        stale, = pending.waiting()
        def busy(req):
            req.usage.update(calls=1, inputs=55, measured=1)
            raise CapacityTimeout("busy")

        resume.scan(busy)
        self.assertFalse(pending.waiting())
        self.assertFalse(pending.claim(stale))
        self.assertFalse(self.results())
        pending.recover()
        with connection() as db:
            db.execute("""UPDATE messages SET required_coverage=jsonb_set(
                required_coverage,'{retry_at}',to_jsonb(now()-interval '1 second')) WHERE id=%s""", (stale.id,))
        self.assertFalse(pending.claim(stale))
        current, = pending.waiting()
        self.assertEqual(current.spec["prior_usage"]["inputs"], 55)
        self.invoke.side_effect = [self.end, self.reply]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        notice, = self.results()
        self.assertEqual((notice["turn_id"], notice["status"]), (stale.id, "COMPLETED"))
        self.assertEqual(notice["usage"]["calls"], 4)
        self.assertEqual(notice["usage"]["inputs"], 55)

    def test_retry_bounded_and_stale_claim_cannot_reschedule(self):
        from videomind.runtime.resources import CapacityTimeout

        self.queue()
        self.part(1)
        old, = pending.waiting()
        self.assertTrue(pending.claim(old))
        pending.recover()
        req, = pending.waiting()
        self.assertTrue(pending.claim(req))
        self.assertFalse(pending.reschedule(old, 0))
        self.assertTrue(pending.reschedule(req, 0))
        self.assertFalse(pending.finish(req, "迟到"))
        resume.scan(Mock(side_effect=CapacityTimeout("busy")))
        self.assertFalse(pending.waiting())
        self.assertEqual(self.results()[0]["status"], "FAILED")

    def test_partial_resume_can_wait_for_full_without_repeating_model(self):
        from videomind.workflow.coverage import AwaitVideo

        row = self.chat.context().select()
        spec = {
            "tasks": {str(self.video): str(self.task)}, "vision": False,
            "needs": {str(self.video): [{"mode": "any"}]},
        }
        pending.enqueue(self.chat.store, self.chat.store.version(), "梳理全过程", row, spec)
        respond = Mock(side_effect=[AwaitVideo(row, "full"), ("已核实", [], [])])
        resume.scan(respond)
        resume.scan(respond)
        self.assertEqual(respond.call_count, 1)
        self.assertEqual(pending.waiting()[0].spec["needs"][str(self.video)][0]["mode"], "full")
        self.repo.update(self.task, status="READY", total_parts=1, completed_parts=1)
        resume.scan(respond)
        self.assertEqual(self.results()[0]["content"], "已核实")

    def test_failure_and_retry(self):
        self.queue()
        self.repo.update(self.task, status="FAILED")
        model = Mock()
        resume.scan(model)
        model.assert_not_called()
        self.assertEqual(self.results()[0]["status"], "FAILED")
        self.repo.update(self.task, status="PARTIAL")
        self.assertIn("问题已保存", self.queue())
        self.part(1)
        resume.scan(Mock(side_effect=ValueError()))
        self.assertEqual(len(self.results()), 2)

    def test_foreground_survives_background_commit(self):
        self.queue()
        self.part(1)
        snapshot = self.chat.store.clear_snapshot()

        def foreground(messages):
            with ThreadPoolExecutor(1) as executor:
                executor.submit(resume.scan, lambda req: ("后台回答", [], [])).result(timeout=10)
            return AIMessage(content='{"chat":"前台回答"}')

        self.chat.model.invoke.return_value = AIMessage(content='{"verdict":"chat"}')
        self.invoke.side_effect = foreground
        self.assertEqual(self.chat.ask("你好").text, "前台回答")
        self.assertEqual([t.answer for t in self.chat.store.turns()], ["后台回答", "前台回答"])
        with self.assertRaisesRegex(ValueError, "重新确认"):
            self.chat.store.clear(*snapshot)
        self.assertEqual(len(self.chat.store.turns()), 2)

    def test_parallel_append_and_clear_barrier(self):
        store = self.chat.store
        version = store.version()
        with ThreadPoolExecutor(2) as executor:
            jobs = [
                executor.submit(store.save, self.video, str(i), str(i), [], version=version)
                for i in range(2)
            ]
            for job in jobs:
                job.result(timeout=10)
        self.assertEqual({t.answer for t in store.turns()}, {"0", "1"})
        store.clear(store.version())
        with self.assertRaises(ValueError):
            store.save(self.video, "旧问题", "迟到", [], version=version)
        self.assertFalse(store.turns())

    def test_compare_data_ready_at_different_times(self):
        other, task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "第二个", "new")
        self.chat.current_video_id = other
        pair = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "a",
                    "name": "get_video_content",
                    "args": {"video_id": "1", "start_ms": 90000, "end_ms": 100000},
                },
                {
                    "id": "b",
                    "name": "get_video_content",
                    "args": {"video_id": "2", "start_ms": 0, "end_ms": 10000},
                },
            ],
        )
        self.invoke.side_effect = [pair, pair]
        self.assertIn("问题已保存", self.chat.ask("对比两个视频").text)
        self.assertIn("无需重复", self.chat.ask("对比两个视频").text)
        (req,) = pending.waiting()
        self.assertEqual(req.spec["tasks"], {str(self.video): str(self.task), str(other): str(task)})
        self.assertEqual(req.question, "对比两个视频")
        self.assertIn(str(self.task), req.spec["tasks"].values())
        self.part(1)
        wait = Mock()
        resume.scan(wait)
        wait.assert_not_called()
        p = PartRepository().create(task, other, 0, 0, 10000, status="READY")
        SegmentRepository().create(other, "SUBTITLE", 0, 9000, "讲解键盘", part_id=p)
        self.repo.update(task, status="READY", total_parts=1, completed_parts=1)
        self.repo.select_video(self.session, self.video)
        self.invoke.side_effect = [
            pair,
            AIMessage(content='{"answer":"分别讨论缓存和键盘","sources":[{"id":"S0001"},{"id":"S0002"}]}'),
        ]
        resume.scan(lambda req: resume.answer(req, lambda: self.chat.model))
        resume.scan(wait)
        wait.assert_not_called()
        (turn,) = self.chat.store.turns()
        self.assertEqual(set(turn.scope), {other, self.video})
        self.assertEqual([e["start_ms"] for e in turn.evidence], [90000, 0])
        self.assertEqual(ChatService(self.chat.conversation_id).current_video_id, self.video)
        self.assertFalse(pending.waiting())

    def test_already_failed_second_read_does_not_queue_partial_comparison(self):
        _, task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "另一个", "new")
        self.repo.update(task, status="FAILED")
        self.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "a",
                    "name": "get_video_content",
                    "args": {"video_id": "1", "start_ms": 90000, "end_ms": 100000},
                },
                {"id": "b", "name": "get_video_content", "args": {"video_id": "2"}},
            ],
        )
        with self.assertRaisesRegex(ValueError, "任务已结束"):
            self.chat.ask("比较两段")
        self.assertFalse(pending.waiting())

    def test_second_failed_video_is_not_hidden_by_first_wait(self):
        _, task, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "另一个", "new")
        self.invoke.side_effect = [
            call(
                "search_video",
                query="缓存",
                video_ids=["1", "2"],
                start_ms=90000,
                end_ms=100000,
            )
        ]
        self.chat.ask("比较两段")
        self.repo.update(task, status="FAILED")
        responder = Mock()
        resume.scan(responder)
        responder.assert_not_called()
        self.assertFalse(pending.waiting())
        self.assertEqual(self.results()[0]["status"], "FAILED")

    def test_same_question_distinct_ranges(self):
        self.invoke.side_effect = [
            self.end,
            call("get_video_content", start_ms=180000, end_ms=190000),
        ]
        for _ in range(2):
            self.assertIn("问题已保存", self.chat.ask("这里讲什么").text)
        self.assertEqual(len(pending.waiting()), 2)

    def test_replaced_after_claim(self):
        self.queue()
        (req,) = pending.waiting()
        self.assertTrue(pending.claim(req))
        self.repo.register(self.session, self.repo.details(self.task).source, "LOCAL", "更新", "new")
        pending.finish(req, "过时内容")
        self.assertFalse(self.chat.store.turns())
        self.assertIn("来源已变更", self.results()[0]["reply_error"])

    def test_explicit_multi_wait(self):
        other, _, _ = self.repo.register(self.session, str(uuid4()), "LOCAL", "其他", "new")
        self.invoke.return_value = AIMessage(content='{"wait_for":{"mode":"full","video_ids":["1","2"]}}')
        self.assertIn("问题已保存", self.chat.ask("对比全片").text)
        (req,) = pending.waiting()
        self.assertEqual(set(req.spec["needs"]), {str(self.video), str(other)})

    def test_superseded_task(self):
        self.queue()
        self.repo.create(self.video, conversation_id=self.session, config_fingerprint="updated")
        responder = Mock()
        resume.scan(responder)
        responder.assert_not_called()
        self.assertIn("来源已变更", self.results()[0]["reply_error"])
