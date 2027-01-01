"""跨片取证、字段与调用预算。所有模型与存储都使用本地替身。"""

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.assembly import ClipResult, combine_videos, synthesize
from videomind.core.comparison import _review_payload
from videomind.rag.hybrid import SearchResult
from videomind.runtime.model import MeteredModel, Usage
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def reply(**data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


class ComparisonPipelineTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            SessionVideo(
                uuid4(),
                title,
                10000,
                uuid4(),
                "READY",
                "READY",
                1,
                1,
                None,
                [[0, 10000]],
                "LOCAL",
                False,
            )
            for title in ("北区", "南区", "东区")
        ]
        self.ctx = ToolContext(uuid4(), self.rows[0].id)
        self.ctx.videos = lambda: self.rows
        self.model = Mock()

    def test_review_transmits_each_id_once_and_keeps_binding(self):
        a, b = Cue("S1", 0, 1, "共用原文"), Cue("S2", 1, 2, "共用原文")
        data = _review_payload(
            "对比", [("计量", "甲", [a], None), ("批次", "乙", [a, b], None)]
        )
        self.assertEqual(data["passages"], {"S1": "共用原文", "S2": "共用原文"})
        self.assertEqual(data["facts"][1]["sources"], ["S1"])
        self.assertEqual(data["facts"][2]["sources"], ["S1", "S2"])

    def test_complete_transcript_skips_ranking_only_for_unrestricted_short_reads(self):
        speech = [
            (uuid4(), "ASR", i * 100, (i + 1) * 100, "一段口述") for i in range(140)
        ]
        with (
            patch("videomind.context.session.SegmentRepository") as repo,
            patch(
                "videomind.context.session.search",
                return_value=SearchResult([], "混合检索", {}),
            ) as search,
        ):

            def lookup(rows, *, end=None, whole=True, locate=False):
                repo.return_value.evidence.return_value = rows
                return self.ctx.lookup(
                    self.ctx.conversation_id,
                    self.rows[0].task_id,
                    0,
                    end,
                    "",
                    "仓库",
                    whole=whole,
                    locate=locate,
                )[1]

            self.assertEqual(lookup(speech).hits, speech)
            search.assert_not_called()
            lookup(speech, end=4000)
            lookup(speech, whole=False)
            lookup(speech, locate=True)
            lookup([*speech, speech[-1]])
            lookup([*speech, (uuid4(), "OCR", 0, 1, "标签")])
            lookup([*speech, (uuid4(), "FRAME_DESCRIPTION", 0, 1, "货架")])
            lookup([(uuid4(), "ASR", 0, 1, "字" * 1201)])
            self.assertEqual(search.call_count, 7)

    def test_three_sources_table_uses_one_plan_and_two_calls_per_source(self):
        agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        memory = Mock(visible_turns=(), previous_question="")
        memory.build.return_value = ([], "")

        def evidence(conversation, task, **kwargs):
            self.assertEqual(conversation, self.ctx.conversation_id)
            name = next(r.title for r in self.rows if r.task_id == task)
            return [
                (uuid4(), "ASR", 0, 5000, name + "到货准确"),
                (uuid4(), "ASR", 5000, 10000, name + "包装完整"),
            ]

        def respond(messages, **kwargs):
            data = json.loads(messages[-1].content)
            if "speech" in data:
                self.assertEqual(len({s[:2] for s in data["speech"].values()}), 1)
                return reply(
                    到货={"text": data["speech"]["1"], "ids": [1]},
                    包装={"text": data["speech"]["2"], "ids": [2]},
                )
            if "passages" in data:
                self.assertEqual(len(data["passages"]), 2)
                return reply(keep=[1, 2])
            return reply(mode="compare", targets=[1, 2, 3], dimensions=["到货", "包装"])

        self.model.invoke.side_effect = respond
        with (
            patch("videomind.context.session.SegmentRepository") as repo,
            patch("videomind.context.session.search") as search,
        ):
            repo.return_value.evidence.side_effect = evidence
            text = agent.ask("把三个视频的到货和包装整理成三行表格", memory=memory)
            search.assert_not_called()
        self.assertEqual(agent.model.usage.calls, 7)
        self.assertEqual(len(text.splitlines()), 5)
        self.assertEqual([r["item"] for r in agent.evidence], [1, 1, 2, 2, 3, 3])
        self.assertEqual(len(self.ctx.comparison_notes), 3)
        for i, row in enumerate(self.rows):
            self.assertIn(row.title + "包装完整", text.splitlines()[2 + i])

    def test_verified_long_field_is_not_reparsed_from_punctuation(self):
        label = "客户反馈中关于配送时效以及到货状态的描述"
        self.ctx.question = f"请按{label}整理成表格"
        self.ctx.dimensions = (label,)
        self.ctx.verified_cells = {label: "到货快：外箱完好"}
        ref = {
            "video_id": str(self.rows[0].id),
            "task_id": str(self.rows[0].task_id),
            "segment_id": "a",
        }
        a = Mock(context=self.ctx, compact_comparison=True, evidence=[ref, dict(ref)])
        self.ctx.field_status = {label: "verified"}
        clip = ClipResult.collect(self.rows[0], a, "到货快：外箱完好")
        refs = []
        answer = combine_videos(
            self.model, self.ctx, self.rows, {1: "到货"}, [clip], Mock(), refs
        )
        self.assertIn(f"| 视频 | {label} |", answer)
        self.assertNotIn("其他", answer)
        self.assertEqual(len(refs), 1)
        self.model.invoke.assert_not_called()

    def test_incorrect_task_never_enters_comparison(self):
        a = Mock(evidence=[{"video_id": str(self.rows[0].id), "task_id": str(uuid4())}])
        clip = ClipResult.collect(self.rows[0], a, "不可用")
        self.assertFalse(clip.body)
        self.assertFalse(clip.refs)

    def test_forged_advice_basis_is_not_silently_replaced(self):
        self.model.invoke.return_value = reply(
            analysis="建议采用错误方案", basis={"1": [999], "2": [1]}
        )
        text = synthesize(self.model, "比较", {1: "可靠", 2: "普通"})
        self.assertNotIn("错误方案", text)
        self.model.invoke.assert_called_once()

    def _clip(self, n, text, compact=False):
        row = self.rows[n - 1]
        ref = {
            "video_id": str(row.id),
            "task_id": str(row.task_id),
            "segment_id": str(n),
        }
        return ClipResult.collect(
            row,
            Mock(
                context=ToolContext(uuid4()), evidence=[ref], compact_comparison=compact
            ),
            text,
        )

    def test_out_of_order_results_do_not_leak_to_other_video(self):
        clips = [self._clip(2, "乙"), self._clip(1, "甲")]
        with self.assertRaisesRegex(ValueError, "来源"):
            combine_videos(
                self.model, self.ctx, self.rows, {1: "甲", 2: "乙"}, clips, Mock(), []
            )
        self.assertFalse(self.ctx.comparison_notes)
        self.model.invoke.assert_not_called()

    def test_same_evidence_repeated_supplement_skips_consistency(self):
        clip = self._clip(1, "甲")
        clip.supplement(self.model, "测试", self._clip(1, "甲"))
        self.assertEqual(clip.body, "甲")
        self.assertEqual(len(clip.refs), 1)
        self.model.invoke.assert_not_called()

    def test_mixed_results_supplement_only_missing_noncompact_clip(self):
        self.ctx.question = "把重量和价格整理成表格"
        self.ctx.dimensions = ("重量", "价格")
        short = self._clip(1, "重量：轻", True)
        short.coverage = {"重量": "verified", "价格": "not_found"}
        long = self._clip(2, "重量：重")
        self.model.invoke.side_effect = [
            reply(missing=[{"video": 1, "question": "价格"}]),
            reply(compatible=True),
        ]
        supplement = Mock(
            return_value=(Mock(evidence=list(long.refs.values())), "价格：便宜", None)
        )
        result = combine_videos(
            self.model,
            self.ctx,
            self.rows,
            {1: "甲", 2: "乙"},
            [short, long],
            supplement,
            [],
        )
        supplement.assert_called_once()
        self.assertEqual(supplement.call_args.args[:2], (1, self.rows[1].id))
        request = json.loads(self.model.invoke.call_args_list[0].args[0][-1].content)
        self.assertEqual(set(request["titles"]), {"2"})
        self.assertNotIn("1", request["verified"])
        self.assertIn("价格：便宜", result)
        self.assertIn("未核实", result)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_table_with_recommendation_requires_separate_approval(self):
        self.ctx.question = "请用表格列出价格并推荐"
        self.ctx.dimensions = ("价格",)
        clips = [self._clip(1, "价格：低", True), self._clip(2, "价格：高", True)]
        self.model.invoke.side_effect = [
            reply(analysis="建议先选低价方案", basis={"1": [1], "2": [1]}),
            reply(supported=False),
        ]
        output = combine_videos(
            self.model, self.ctx, self.rows, {1: "甲", 2: "乙"}, clips, Mock(), []
        )
        self.assertIn("价格：低", output)
        self.assertNotIn("建议先选低价方案", output)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_fully_covered_regular_table_needs_no_gap_or_summary_call(self):
        self.ctx.question = "请将状态整理成表格"
        self.ctx.dimensions = ("状态",)
        clips = [self._clip(1, "状态：正常"), self._clip(3, "状态：故障")]
        output = combine_videos(
            self.model, self.ctx, self.rows, {1: "甲", 3: "丙"}, clips, Mock(), []
        )
        self.assertIn("状态：故障", output)
        self.model.invoke.assert_not_called()
