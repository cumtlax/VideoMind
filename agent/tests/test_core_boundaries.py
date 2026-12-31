"""隔离检查规划、工具执行和答案整合的边界。"""

import unittest
from unittest.mock import Mock
from uuid import uuid4

from videomind.context.session import ToolContext
from videomind.core.assembly import combine_videos
from videomind.core.executor import ToolExecutor
from videomind.core.planner import parse_plan, prepare_items


class CoreBoundaryTests(unittest.TestCase):
    def test_plan_keeps_numbers_and_shares_budget_without_spending_it(self):
        ctx = ToolContext(uuid4(), question="题干 6. 甲 7. 乙 8. 丙", batch_frames=8)
        ctx.videos = list
        items = prepare_items(Mock(), ctx, "题干", ["甲", "乙", "丙"], None)
        self.assertEqual([p.number for p in items], [6, 7, 8])
        self.assertEqual([p.frames for p in items], [3, 3, 2])
        self.assertEqual(items[0].question, "题干\n甲")
        self.assertEqual(ctx.batch_frames, 8)
        self.assertFalse(ctx.touched)

    def test_related_questions_share_only_a_single_target(self):
        import json

        from videomind.runtime.model import MeteredModel, Usage

        items = ["买了多少？","为什么？","用在哪里？"]
        ctx = ToolContext(uuid4(),question="".join(items))
        ctx.videos = lambda: [Mock(), Mock()]
        ctx.listing = lambda: "1. 甲 2. 乙"
        raw = Mock()
        for targets, count in [([1,1,1],1),([1,1,2],3)]:
            raw.invoke.return_value.content = json.dumps({
                "items":[{"video":n,"visual":False} for n in targets], "shared_query":"购买数量 原因 用途"
            })
            plan = prepare_items(MeteredModel(raw,Usage()),ctx,"",items,None)
            self.assertEqual(len(plan),count)
            if count == 1:
                self.assertEqual(plan[0].question, ctx.question)
                self.assertEqual(plan[0].options["video"],1)

    def test_numbered_subquestions_cannot_silently_change_current_video(self):
        from unittest.mock import patch

        rows = [Mock(id=uuid4()), Mock(id=uuid4())]
        ctx = ToolContext(uuid4(),rows[0].id,question="1. 规则 2. 代码 3. 视频2说了什么")
        ctx.videos = lambda: rows
        ctx.listing = lambda: "*1. 甲 2. 乙"
        plan = {i: {"video":2,"independent":True} for i in range(3)}
        with patch("videomind.core.planner.plan_batch", return_value=plan):
            items = prepare_items(Mock(),ctx,"",["规则","代码","视频2说了什么"],None)
        self.assertEqual([item.target(ctx,rows).id for item in items], [rows[0].id,rows[0].id,rows[1].id])

    def test_invalid_comparison_is_distinct_from_regular_answer(self):
        ctx = Mock()
        ctx.videos.return_value = [Mock(), Mock()]
        self.assertEqual(parse_plan('{"comparison":[]}', "比较", ctx), ([], {}))
        self.assertEqual(parse_plan('{"answer":"答复"}', "比较", ctx), ([], None))

    def test_parallel_read_plan_cannot_add_another_video(self):
        from videomind.core.planner import plan_parallel_reads
        from videomind.runtime.model import MeteredModel, Usage

        rows = [Mock(id=uuid4(), title=t) for t in ("一", "二", "三")]
        ctx = ToolContext(uuid4(), rows[0].id, question="比较前两片")
        ctx.videos = lambda: rows
        raw = Mock()
        model = MeteredModel(raw, Usage())
        calls = [{"name": "search_video", "args": {"video_ids": ["1", "2"], "query": "问题"}}]
        raw.invoke.return_value.content = (
            '{"comparison":[{"video":1,"question":"甲"},{"video":3,"question":"乙"}]}'
        )
        self.assertEqual(plan_parallel_reads(model, ctx, calls), {})
        raw.invoke.return_value.content = (
            '{"comparison":[{"video":1,"question":"甲"},{"video":2,"question":"乙"}]}'
        )
        self.assertEqual(plan_parallel_reads(model, ctx, calls), {1: "甲", 2: "乙"})
        self.assertEqual(
            plan_parallel_reads(model, ctx, calls + [{"name": "create_output", "args": {}}]), {}
        )
        self.assertEqual(model.usage.calls, 2)

    def test_duplicate_calls_never_reinvoke_tool(self):
        ctx = ToolContext(uuid4())
        tool = Mock()
        tool.invoke.return_value = "资料"
        log, messages = [], []
        executor = ToolExecutor(ctx, [tool], {"search_video": tool}, [], log, None)
        call = {"id": "one", "name": "search_video", "args": {"query": "问题"}}
        executor.execute([call], messages)
        executor.execute([dict(call, id="two")], messages)
        tool.invoke.assert_called_once_with(call["args"])
        self.assertEqual(len(log), 1)
        self.assertEqual([m.tool_call_id for m in messages], ["one", "two"])
        self.assertNotIn("资料", messages[1].content)

    def test_cross_video_rejects_evidence_from_previous_task(self):
        ctx = ToolContext(uuid4(), question="比较")
        row = Mock(id=uuid4(), task_id=uuid4(), title="甲")
        result = Mock(evidence=[{"video_id": str(row.id), "task_id": str(uuid4())}])
        model = Mock()
        model.invoke.return_value.content = '{"missing":[]}'
        refs = []
        answer = combine_videos(model, ctx, [row], {1: "问题"}, [(result, "旧任务内容")], Mock(), refs)
        self.assertFalse(refs)
        self.assertNotIn("旧任务内容", answer)
