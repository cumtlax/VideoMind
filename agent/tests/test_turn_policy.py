"""规划边界、证据覆盖与修订回归，使用本地替身。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.assembly import combine_videos, evidence_conclusion
from videomind.core.claims import approved_indices, validate_claim
from videomind.core.comparison import _claims, record_coverage
from videomind.core.constraints import OutputLimits, question_parts
from videomind.core.evidence import VerifiedPartial, check_answer
from videomind.core.planner import TurnInput, TurnPlan, plan_turn
from videomind.core.tools import channel_summary
from videomind.runtime.model import MeteredModel, Usage
from videomind.video.media import Cue


class TurnPolicyTests(unittest.TestCase):
    def test_url_parameters_are_not_questions(self):
        self.assertEqual(
            question_parts("https://example.org/v?p=2 谁主持？谁先走？"),
            ["谁主持", "谁先走"],
        )

    def test_same_power_is_not_the_same_object(self):
        answer = evidence_conclusion(
            "第一段视频提到甲车功率50瓦吗？", {1: "甲车待核实", 2: "乙车额定50瓦"}, ()
        )
        self.assertNotIn("能确认的是视频 2", answer)

    def test_sequential_events_require_their_own_sources(self):
        cues = {"S1": Cue("S1", 0, 1, "初始化耗时20秒"), "S2": Cue("S2", 1, 2, "排序耗时32秒")}
        for key, cue in cues.items():
            claim = {"answer": cue.text, "sources": [{"id": key, "quote": cue.text}]}
            validate_claim(claim, cues, "")
            with self.assertRaises(ValueError):
                validate_claim(dict(claim, answer=cues["S2" if key == "S1" else "S1"].text), cues, "")

    def test_field_cannot_invent_number(self):
        rows = [{"field": "峰值99瓦", "text": "实测稳定", "ids": [1]}]
        self.assertFalse(list(_claims(rows, {1: Cue("S1", 0, 1, "实测稳定")}, "功率")))

    def test_continuous_speech_is_not_sparse(self):
        row = SimpleNamespace(
            id=uuid4(), task_id=uuid4(), status="READY", duration_ms=600000
        )
        ctx = ToolContext(uuid4(), row.id, question="字幕、口述和环境音")
        with (
            patch.object(ctx, "select", return_value=row),
            patch.object(ctx, "prepare_output"),
            patch("videomind.core.tools.SegmentRepository") as repo,
        ):
            repo.return_value.evidence.return_value = [
                (uuid4(), "ASR", i * 5000, (i + 1) * 5000, "口述") for i in range(120)
            ]
            self.assertNotIn("零散", channel_summary(ctx, row))

    def test_only_one_video_overrides_comparison(self):
        model = Mock()
        model.invoke.return_value = AIMessage(
            content='{"mode":"compare","targets":[1,2]}'
        )
        rows = [SimpleNamespace(id=uuid4(), title=t) for t in ("甲", "乙")]
        plan = plan_turn(
            MeteredModel(model, Usage()),
            "只看第一段视频，是否提到过功率？",
            [AIMessage(content=""), AIMessage(content="清单")],
            videos=rows,
        )
        self.assertFalse(plan.targets)

    def test_scope_does_not_cross_task_versions(self):
        video = uuid4()
        old = SimpleNamespace(id=video, task_id=uuid4())
        ctx = ToolContext(uuid4(), video)
        ctx.videos = lambda: [SimpleNamespace(id=video, task_id=uuid4())]
        with self.assertRaisesRegex(ValueError, "变化"):
            TurnInput.read("只看第一段视频").bind(TurnPlan("fact"), ctx, [old])

    def test_pinned_request_rejects_fresh_comparison(self):
        row = SimpleNamespace(id=uuid4(), task_id=uuid4())
        ctx = ToolContext(uuid4(), row.id, pinned={str(row.id): str(row.task_id)})
        ctx.videos = lambda: [row]
        plan = TurnInput.read("分析这两段视频").bind(
            TurnPlan("compare", targets=(1, 2)), ctx, [row]
        )
        self.assertFalse(plan.targets)
        self.assertFalse(VideoAgent(Mock(), ctx)._can_expand(Mock(executed=False)))

    def test_compact_coverage_uses_only_new_visual_lead(self):
        rows = [
            SimpleNamespace(id=uuid4(), task_id=uuid4(), title=name, status="READY")
            for name in ("甲", "乙")
        ]
        ctx = ToolContext(uuid4(), rows[0].id, question="把重量和价格整理成表格")
        ctx.dimensions = ("重量", "价格")
        results = []
        for i, row in enumerate(rows):
            child = ToolContext(ctx.conversation_id, row.id, dimensions=ctx.dimensions)
            if i == 0:
                child.record(row, "S1", "OCR", 0, 500)
                child.seen["S1"] = Cue("S1", 0, 0.5, "价格清单")
            record_coverage(child, {"重量"}, set())
            self.assertEqual(
                child.field_status["价格"], "visual_pending" if i == 0 else "not_found"
            )
            agent = SimpleNamespace(
                context=child,
                compact_comparison=True,
                evidence=[{"video_id": str(row.id), "task_id": str(row.task_id)}],
            )
            results.append((agent, "重量：较轻"))
        supplement = Mock(return_value=(SimpleNamespace(evidence=[]), "", None))
        model = Mock()
        answer = combine_videos(
            model,
            ctx,
            rows,
            {1: "重量和价格", 2: "重量和价格"},
            results,
            supplement,
            [],
        )
        supplement.assert_called_once()
        self.assertEqual(supplement.call_args.args[:2], (0, rows[0].id))
        self.assertIn("价格", supplement.call_args.args[2])
        self.assertNotIn("重量", supplement.call_args.args[2])
        model.invoke.assert_not_called()
        self.assertEqual(answer.count("未核实"), 2)

    def test_invalid_indices_are_never_approved(self):
        for ids in [[0], [True], [1, 1], [3], ["1"], None]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                approved_indices(ids, 2)
        self.assertEqual(approved_indices([2, 1], 2), (0, 1))

    def test_repair_cannot_trade_sources(self):
        original = {"segment_id": "first"}
        partial = VerifiedPartial("已核实的要点", [original], False)
        fixed = ("无关修订", [{"segment_id": "other"}])
        answer, refs = partial.resolve(fixed, "问题", OutputLimits())
        self.assertIn("已核实的要点", answer)
        self.assertEqual(refs, [original])

    def test_retry_same_sources_with_rephrased_draft_only_once(self):
        ctx = ToolContext(uuid4())
        ctx.visible = {"S1"}
        agent = VideoAgent(Mock(), ctx)
        with patch("videomind.core.agent.repair_answer", return_value=None) as retry:
            agent._repair_once("题目", prior="初稿")
            agent._repair_once("题目", prior="同一问题的改写")
            retry.assert_called_once()
            ctx.visible.add("S2")
            agent._repair_once("题目")
            self.assertEqual(retry.call_count, 2)

    def test_local_validation_once_per_claim_even_on_partial_verdict(self):
        row = SimpleNamespace(id=uuid4(), task_id=uuid4(), title="测试")
        ctx = ToolContext(uuid4(), row.id, question="讲了什么")
        ctx.request = TurnInput.read(ctx.question)
        ctx.videos = lambda: [row]
        ctx.touched.add(row.id)
        claims = []
        for i, text in enumerate(("甲", "乙")):
            key = f"S{i}"
            ctx.seen[key] = Cue(key, i, i + 1, text)
            ctx.record(row, key, "ASR", 1000 * i, 1000 * i + 1000)
            claims.append({"answer": text, "sources": [{"id": key}]})
        ctx.visible = set(ctx.seen)
        model = Mock()
        model.invoke.return_value = AIMessage(
            content='{"verdict":"partial","keep":[1]}'
        )
        with patch(
            "videomind.core.claims.validate_claim", wraps=validate_claim
        ) as local:
            answer, refs = check_answer(
                model, ctx.question, {"claims": claims}, ctx, complete=True
            )
        self.assertEqual(local.call_count, 2)
        self.assertIn("甲", answer)
        self.assertNotIn("乙", answer)
        self.assertEqual(len(refs), 1)
