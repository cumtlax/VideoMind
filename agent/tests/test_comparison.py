"""多视频取证、比较和追问纠错。全部模型由本地替身提供。"""

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.assembly import _grounded_comparison, combine_videos
from videomind.core.comparison import extract_facts
from videomind.core.planner import TurnPlan, parse_plan, plan_turn
from videomind.core.reconcile import reconcile
from videomind.runtime.model import MeteredModel, Usage
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def message(**data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = [SessionVideo(uuid4(), title, 10000, uuid4(), "READY", "READY", 1, 1,
                                  None, [[0, 10000]], "LOCAL", False) for title in "甲乙丙"]
        self.ctx = ToolContext(uuid4(), self.rows[1].id, question="比较视频1和3")
        self.ctx.videos = lambda: self.rows
        self.model = Mock()
        self.agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        self.refs = [{"video_id": str(r.id), "task_id": str(r.task_id), "type":"ASR",
                      "segment_id":str(uuid4()), "start_ms":0, "end_ms":1000} for r in self.rows]

    def test_two_verified_videos_still_compare_with_third_missing(self):
        self.ctx.question = "请把三个视频的场景整理成表格并比较"
        self.model.invoke.side_effect = [
            message(missing=[]),
            message(analysis="测试场景不同，不能直接比较。", basis={"1":[1], "3":[1]}),
            message(supported=True),
        ]
        results = [(Mock(evidence=self.refs[:1]), "室内实测"),
                   (Mock(evidence=[]), "未经核实的结论"),
                   (Mock(evidence=self.refs[2:]), "室外实测")]
        refs = []
        answer = combine_videos(self.model, self.ctx, self.rows, {1:"甲",2:"乙",3:"丙"},
                                results, Mock(), refs)
        self.assertIn("不能直接比较", answer)
        self.assertIn("视频 2", answer)
        self.assertIn("|", answer)
        self.assertNotIn("未经核实", answer)
        self.assertEqual([r["item"] for r in refs], [1,3])

    def test_fact_indices_bind_numbers_and_reject_missing_video(self):
        facts = {1:"平均功耗3.21 W\n平均帧率60 FPS", 3:"平均功耗4.56 W"}
        basis = {"1":[1,2], "3":[1]}
        self.assertTrue(_grounded_comparison("视频1功耗3.21 W，视频1帧率60 FPS",basis,facts))
        self.assertFalse(_grounded_comparison("视频1功耗4.56 W",basis,facts))
        self.assertFalse(_grounded_comparison("视频2功耗3.21 W",basis,facts))
        for invalid in ([0], [3], [True], [1,1], []):
            self.assertFalse(_grounded_comparison("对比",dict(basis, **{"1":invalid}),facts))

    def test_comparison_table_aligns_verified_labels_and_keeps_unclassified_text(self):
        from videomind.core.assembly import _comparison_table

        text = _comparison_table({1:"甲|测试", 3:"丙"}, {
            1:"画质：高清\n时长：30 分钟", 3:"时长方面，实测 5 分钟\n额外条件未说明",
        }, "比较时长和画质，用表格", False)
        self.assertIn("| 视频 | 时长 | 画质 | 其他 |", text)
        self.assertIn(r"甲\|测试 | 时长：30 分钟 | 画质：高清", text)
        self.assertIn("丙 | 时长方面，实测 5 分钟 | 未核实 | 额外条件未说明", text)

    def test_partial_synthesis_rejects_reassigning_an_absent_source(self):
        self.model.invoke.side_effect = [
            message(missing=[]), message(analysis="视频2也在室内实测", basis={"1":[1], "3":[1]})
        ]
        output = combine_videos(self.model, self.ctx, self.rows, {1:"甲", 2:"乙", 3:"丙"},
            [(Mock(evidence=self.refs[:1]), "室内实测"), (Mock(evidence=[]), ""),
             (Mock(evidence=self.refs[2:]), "室外实测")], Mock(), [])
        self.assertNotIn("视频2也在", output)
        self.assertIn("室外实测", output)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_all_video_summary_even_if_planner_omits_targets(self):
        self.model.invoke.return_value = message(mode="summary", video=1, targets=[])
        answer = plan_turn(self.agent.model, "分别用一句话介绍这三个视频各自重点测了什么，请标明视频编号和标题。",
                           [SystemMessage(content=""),HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual(answer.targets, (1,2,3))
        self.assertTrue(answer.compact)

    def test_rejected_comparison_can_retry_once_under_budget(self):
        from videomind.core.assembly import synthesize

        self.model.invoke.side_effect = [
            message(analysis="视频1伪造99W", basis={"1":[1],"3":[1]}),
            message(analysis="场景不同，无法排名", basis={"1":[1],"3":[1]}),
            message(supported=True),
        ]
        answer = synthesize(self.agent.model, "比较", {1:"室内", 3:"室外"})
        self.assertIn("场景不同", answer)
        self.assertNotIn("99W", answer)
        self.assertEqual(self.model.invoke.call_count, 3)

    def test_attribution_question_checks_all_videos(self):
        from videomind.core.planner import plan_turn

        self.model.invoke.return_value = message(mode="fact", video=1, query="电池能量密度 910Wh/L")
        plan = plan_turn(self.agent.model,
                         "第一段视频里是不是提到电池能量密度 910 瓦时每升？在第几分钟？",
                         [SystemMessage(content=""), HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual(plan.mode, "compare")
        self.assertEqual(plan.targets, (1, 2, 3))

    def test_current_followup_ignores_stale_compare_and_pins_tools(self):
        question = "这段视频里，你刚才提到的5.27瓦和45.3度来自哪个场景？请给出画面依据。"
        self.model.invoke.return_value = message(mode="compare", targets=[1,3], inherit_comparison=True,
                                                 video=3, query="游戏功耗和温度")
        turn = plan_turn(self.agent.model, question, [SystemMessage(content=""), HumanMessage(content="清单")],
                         comparison={"targets":[1,2,3],"question":"对比"}, videos=self.rows)
        self.assertEqual((turn.route, turn.targets), ("video", ()))
        self.assertEqual(turn.mode, "visual")
        self.assertNotIn("comparison_history", self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(turn.video, "")

    def test_recheck_one_video_overrides_planned_comparison(self):
        self.model.invoke.return_value = message(mode="compare", targets=[1,2,3], inherit_comparison=True,
                                                 recheck=True, query="续航测试条件")
        plan = plan_turn(self.agent.model, "你此前说五个半小时，现在又说5.03小时，核对视频一并说明来源。",
                         [SystemMessage(content=""), HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual((plan.route,plan.video,plan.targets), ("video","1",()))
        self.assertTrue(plan.recheck)

    def test_current_and_numbered_target_keeps_explicit_comparison(self):
        self.model.invoke.return_value = message(mode="compare", targets=[2,3])
        plan = plan_turn(self.agent.model,"把这段视频和视频3的结果对比一下",
                         [SystemMessage(content=""), HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual(plan.targets,(2,3))

    def test_numeric_subject_cannot_borrow_unit_or_value_after_comma(self):
        facts = {1:"功耗3.21 W，帧率60 FPS",3:"功耗4.56 W，帧率90 FPS"}
        basis = {"1":[1],"3":[1]}
        for text in ("视频1功耗3.21 W，帧率90 FPS","视频1功耗60 W","视频1帧率3.21 FPS",
                     "视频1功耗3.21 mW","视频3功耗3.21 W"):
            with self.subTest(text=text):
                self.assertFalse(_grounded_comparison(text,basis,facts))
        self.assertTrue(_grounded_comparison("视频1功耗3.21瓦，帧率60 FPS；视频3功耗4.56 W",basis,facts))

    def test_numeric_facts_cannot_swap_objects_in_same_video(self):
        facts = {1:"《甲》平均功耗3.21 W\n《乙》平均功耗4.56 W",2:"《甲》平均功耗4.56 W"}
        basis = {"1":[1,2],"2":[1]}
        self.assertFalse(_grounded_comparison("视频1《甲》功耗4.56 W", basis, facts))
        self.assertTrue(_grounded_comparison("视频1《乙》功耗4.56 W", basis, facts))

    def test_recheck_unseen_time_does_not_admit_mistake(self):
        from videomind.core.reconcile import check_premise, premise_note

        self.ctx.question = "你刚才说是在07:05附近，这是同一个场景吗？"
        self.agent.plan = TurnPlan("visual", recheck=True)
        self.agent.evidence = [self.refs[1]]
        history = SimpleNamespace(policy=Mock(),visible_turns=(),comparison_section=lambda _: "04:53 试吃")
        text = check_premise(self.agent, history, "我之前把时间说错了。两个场景不同。")
        self.assertNotIn("说错", text)
        self.assertIn("两个场景不同", text)
        self.assertIn("未找到", text)
        self.assertEqual(premise_note(self.ctx.question, ["回看 00:07:05。"]), "")
        self.assertFalse(premise_note("请看07:05画面。", []))

    def test_only_quoted_dimensions_are_kept(self):
        self.model.invoke.return_value = message(
            mode="compare", targets=[1,2], dimensions=["帧率","价格","发热","发热",None])
        plan = plan_turn(self.agent.model, "比较视频1和2的帧率、发热",
                         [SystemMessage(content=""),HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual(plan.dimensions, ("帧率","发热"))

    def test_dimension_gaps_retrieve_only_missing_fields(self):
        from videomind.core.assembly import coverage_gaps

        self.ctx.dimensions = ("续航","画质")
        self.ctx.question = "比较续航和画质，整理成表格"
        self.assertEqual(coverage_gaps(self.ctx.dimensions, {1:"续航：已测试\n画质：未核实"}), {1:["画质"]})
        first = Mock(evidence=self.refs[:1])
        second = Mock(evidence=self.refs[1:2])
        lookup = Mock(return_value=(first, "画质：清晰", None))
        self.model.invoke.side_effect = [message(missing=[]),message(compatible=True),
                                        message(analysis="画质接近",basis={"1":[2],"2":[2]}),
                                        message(supported=True)]
        result = combine_videos(self.model,self.ctx,self.rows,{1:"甲",2:"乙"},
            [(first,"续航：一般"),(second,"续航：尚可\n画质：清晰")],lookup,[])
        lookup.assert_called_once()
        self.assertIn("画质", lookup.call_args.args[-1])
        self.assertNotIn("续航", lookup.call_args.args[-1])
        self.assertIn("画质接近",result)
        self.assertIn("| 视频 | 续航 | 画质 |",result)

    def test_numeric_frame_uses_local_transcript_and_not_history(self):
        self.ctx.touched.add(self.rows[1].id)
        self.ctx.seen["S1"] = Cue("S1", 160, 166, "5.27瓦")
        self.ctx.seen["S2"] = Cue("S2", 166, 170, "5.27瓦，45.3度")
        self.ctx.refs = {"S1":self.refs[1],"S2":self.refs[1]}
        executor = Mock()
        self.agent._prefetch_numeric_frame("5.27瓦和45.3度来自什么场景？", executor, [])
        self.assertEqual(executor.prefetch.call_args.args[0]["args"]["timestamps"],[168.0])
        executor.reset_mock()
        self.agent._prefetch_numeric_frame("另一个数值为9.21瓦", executor, [])
        executor.prefetch.assert_not_called()

    def test_asr_version_glued_to_duration_needs_independent_support(self):
        from videomind.core.evidence import _source_checks

        self.ctx.refs = {"S1": self.refs[0], "S2": dict(self.refs[0],type="OCR")}
        cues = {"S1":Cue("S1",1,2,"数据库5.03小时综合续航测试模型"), "S2":Cue("S2",1,2,"5.0版 3小时")}
        data = {"answer":"续航测试5.03小时","sources":[{"id":"S1"}]}
        with self.assertRaisesRegex(ValueError,"版本"):
            _source_checks(self.ctx, data, cues, False)
        data["answer"] = "续航测试3小时"
        data["sources"].append({"id":"S2"})
        self.assertEqual(len(_source_checks(self.ctx,data,cues,False)),1)

    def test_unconfirmed_supplement_does_not_erase_verified_answer(self):
        a, b = Mock(evidence=self.refs[:1]), Mock(evidence=self.refs[2:])
        self.model.invoke.side_effect = [
            message(missing=[{"video":1,"question":"场景"}]), message(compatible="true"),
            message(analysis="场景无法对齐",basis={"1":[1],"3":[1]}),message(supported=True),
        ]
        result = combine_videos(self.model,self.ctx,self.rows,{1:"甲",3:"丙"},
            [(a,"室内"),(b,"室外")], Mock(return_value=(a,"未经复核的补充",None)),[])
        self.assertIn("室内",result)
        self.assertNotIn("未经复核的补充",result)

    def test_no_comparison_after_fresh_context_switch(self):
        self.model.invoke.return_value = message(mode="compare", inherit_comparison=True, targets=[1,3])
        plan = plan_turn(self.agent.model,"那续航呢？",
                         [SystemMessage(content=""),HumanMessage(content="清单")], videos=self.rows)
        self.assertEqual((plan.mode,plan.video,plan.targets),("fact","",()))

    def test_shared_numbers_require_support_from_both_videos(self):
        facts = {1:"续航3小时", 2:"续航5小时"}
        basis = {"1":[1],"2":[1]}
        self.assertFalse(_grounded_comparison("视频1和2均为3小时",basis,facts))
        self.assertTrue(_grounded_comparison("视频1为3小时，视频2为5小时",basis,facts))

    def test_duplicate_synthesis_does_not_repeat_review(self):
        from videomind.core.assembly import synthesize

        candidate = message(analysis="无依据的判断",basis={"1":[1],"2":[1]})
        self.model.invoke.side_effect = [candidate, message(supported=False), candidate]
        text = synthesize(self.agent.model, "比较", {1:"甲",2:"乙"})
        self.assertNotIn("无依据的判断",text)
        self.assertEqual(self.model.invoke.call_count,3)

    def test_three_videos_isolate_queries_and_fact_check_each_one(self):
        from videomind.rag.hybrid import SearchResult

        facts = {"1":"室内测试", "2":"室外测试", "3":"综合测试"}
        questions = {k:"测量环境" + k for k in facts}

        def lookup(conversation, task, start, end, kind, query, **kwargs):
            n = next(i for i,r in enumerate(self.rows,1) if r.task_id == task)
            self.assertEqual(query, questions[str(n)])
            row = (uuid4(),"ASR",0,1000,facts[str(n)])
            return [row], SearchResult([row],"ok",{})

        def respond(messages, **kwargs):
            prompt = str(messages)
            present = [t for t in facts.values() if t in prompt]
            self.assertEqual(len(present), 1)
            self.assertNotIn("旧回答", prompt)
            return message(answer=present[0], sources=[{"id":"S0001"}])

        self.model.bind_tools.return_value.invoke.side_effect = respond
        self.model.invoke.side_effect = [
            message(mode="compare", targets=[1,2,3]), message(**questions),
            *[message(verdict="supported") for _ in facts],
            message(missing=[]), message(analysis="场景不同，不能直接排名。", basis=facts),
            message(supported=True),
        ]
        memory = Mock(visible_turns=(), previous_question="")
        memory.build.return_value = ([HumanMessage(content="旧回答", id="vm-q-0")], "")
        with patch.object(self.ctx, "lookup", side_effect=lookup):
            answer = self.agent.ask("对比视频1、2和3的环境", memory=memory)
        self.assertIn("综合分析", answer)
        self.assertEqual([r["item"] for r in self.agent.evidence], [1,2,3])
        self.assertEqual(self.ctx.current_video_id, self.rows[1].id)
        self.assertEqual(len(self.ctx.comparison_notes), 3)
        self.assertEqual(self.model.invoke.call_count, 8)

    def test_inline_plan_requires_exact_video_ids_and_respects_order(self):
        messages = [SystemMessage(content=""), HumanMessage(content="清单")]
        for keys, expected in [([3,1],("设备1","设备3")), ([1],()), ([1,2],()), ([1,1],())]:
            self.model.invoke.return_value = message(mode="compare",targets=[1,3],
                per_video=[{"video":n,"question":f"设备{n}"} for n in keys])
            result = plan_turn(self.agent.model, self.ctx.question, messages, videos=self.rows)
            self.assertEqual(result.per_video,expected)

    def test_gap_draft_still_requires_independent_approval(self):
        a, b = Mock(evidence=self.refs[:1]), Mock(evidence=self.refs[2:])
        for approved in (True,False):
            self.model.reset_mock()
            self.model.invoke.side_effect = [
                message(missing=[],analysis="场景不同",basis={"1":"甲室内","3":"丙室外"}),
                message(supported=approved),
            ]
            output = combine_videos(self.model,self.ctx,self.rows,{1:"甲",3:"丙"},
                [(a,"甲室内"),(b,"丙室外")],Mock(),[])
            self.assertEqual(self.model.invoke.call_count,2)
            self.assertEqual("场景不同" in output,approved)
            self.assertIn("甲室内",output)
            self.assertIn("丙室外",output)

    def test_invalid_draft_uses_normal_synthesis_and_review(self):
        self.model.invoke.side_effect = [
            message(missing=[],analysis="错误归属",basis={"1":"丙室外","3":"甲室内"}),
            message(analysis="场景不同",basis={"1":"甲室内","3":"丙室外"}),
            message(supported=True),
        ]
        output = combine_videos(self.model,self.ctx,self.rows,{1:"甲",3:"丙"},
            [(Mock(evidence=self.refs[:1]),"甲室内"),(Mock(evidence=self.refs[2:]),"丙室外")],Mock(),[])
        self.assertIn("场景不同",output)
        self.assertNotIn("错误归属",output)
        self.assertEqual(self.model.invoke.call_count,3)

    def test_wrong_numeric_attribution_and_forged_basis(self):
        facts = {1:"功耗3.21 W", 3:"功耗4.56 W"}
        basis = {str(n):t for n,t in facts.items()}
        self.assertTrue(_grounded_comparison("视频1功耗3.21 W，视频3功耗4.56 W", basis, facts))
        for draft in ("视频1功耗4.56 W", "视频3功耗9 W", "视频2功耗3.21 W"):
            self.assertFalse(_grounded_comparison(draft, basis, facts))
        for wrong in ({"1":"功耗"}, {"1":basis["3"],"3":basis["1"]}, {"1":"", "3":"功耗"}):
            self.assertFalse(_grounded_comparison("功耗有差异", wrong, facts))

    def test_qualitative_advice_gets_auto_basis_without_numbers(self):
        from videomind.core.assembly import synthesize

        self.model.invoke.side_effect = [
            message(analysis="如果最看重夜间拍照，建议优先考虑影像表现更稳定的一方，续航作为第二考虑。"),
            message(supported=True),
        ]
        answer = synthesize(self.agent.model, "我最看重夜间拍照，其次续航，你建议怎么选？",
                            {1:"夜间偏绿且噪点明显", 2:"未测夜间拍照"})
        self.assertIn("建议", answer)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_missing_or_unverifiable_basis_never_reaches_final_review(self):
        from videomind.core.assembly import synthesize

        self.model.invoke.return_value = message(analysis="未核实的数字")
        answer = synthesize(self.model,"比较",{1:"甲的实验",3:"丙的实验"})
        self.assertNotIn("未核实的数字",answer)
        self.model.invoke.assert_called_once()

    def _short_clip(self, question, *lines):
        ctx = self.ctx
        ctx.comparison_request = question
        ctx.touched = {self.rows[0].id}
        for i, line in enumerate(lines):
            key = f"S{i+1}"
            ctx.seen[key] = Cue(key, i, i+1, line)
            ctx.refs[key] = dict(self.refs[0], start_ms=i*1000, end_ms=(i+1)*1000)
        return ctx

    def test_table_cells_keep_missing_and_reject_bad_ids(self):
        ctx = self._short_clip("将续航、游戏和拍照列成三行表格", "亮屏时间较长", "游戏帧率稳定")
        ctx.dimensions = ("续航","游戏","拍照")
        self.model.invoke.side_effect = [
            message(续航={"text":"亮屏时间长","ids":["1"]}, 游戏={"text":"表现流畅","ids":[2]},
                    拍照={"text":"夜景优秀","ids":[3]}),
            message(keep=[1,2]),
        ]
        answer, refs = extract_facts(self.model,ctx,"")
        self.assertIn("续航：亮屏时间长",answer)
        self.assertIn("游戏：表现流畅",answer)
        self.assertNotIn("夜景",answer)
        self.assertEqual(len(refs),2)
        self.assertEqual(self.model.invoke.call_count,2)

    def test_charge_completion_repairs_and_rechecks_split_phrase(self):
        ctx = self._short_clip("各片充电功率多少，充满需要多久？","设备支持80瓦有线充电，充至100%，",
                               "耗时52分钟，最终涓流保护结束，用时1小时12分钟。")
        self.model.invoke.side_effect = [
            message(facts=[{"field":"charging_power","text":"支持80瓦","ids":[1]}]),
            message(keep=[1,2,3]),
        ]
        answer, refs = extract_facts(self.model,ctx,"")
        self.assertIn("充电功率：支持80瓦",answer)
        self.assertIn("52分钟",answer)
        self.assertIn("1小时12分钟",answer)
        self.assertEqual(len(refs),2)

    def test_only_reviewed_values_reach_answer(self):
        ctx = self._short_clip("充满大约多久？","充到显示百分百耗时是48分钟。","标称90瓦。")
        self.model.invoke.side_effect = [
            message(facts=[{"field":"功率","text":"标称90瓦","ids":[2]},
                           {"field":"时长","text":"只需40分钟","ids":[1]}]),
            message(keep=[1]),
        ]
        answer, refs = extract_facts(self.model,ctx,"")
        self.assertNotIn("分钟",answer)
        self.assertEqual(len(refs),1)
        self.assertEqual(refs[0]["start_ms"],1000)

    def test_mixed_task_speech_is_not_extracted(self):
        ctx = self._short_clip("比较不同场地","甲跑道","乙跑道")
        ctx.refs["S2"]["task_id"] = str(uuid4())
        self.assertIsNone(extract_facts(self.model,ctx,""))
        self.model.invoke.assert_not_called()

    def test_multiple_cell_candidates_keep_one_approved_statement(self):
        ctx = self._short_clip("列成三行表格，比较续航和画质","整体续航很长","画质清晰","细节丰富")
        ctx.dimensions = ("续航","画质")
        self.model.invoke.side_effect = [
            message(续航=[{"text":"整体续航很长","ids":[1]}],
                    画质=[{"text":"画质最佳","ids":[2]},{"text":"细节丰富","ids":[3]}]),
            message(keep=[1,3]),
        ]
        answer,refs = extract_facts(self.model,ctx,"")
        self.assertIn("细节丰富",answer)
        self.assertNotIn("画质最佳",answer)
        self.assertEqual([r["start_ms"] for r in refs],[0,2000])

    def test_charge_nodes_keep_power_and_join_wireless(self):
        ctx = self._short_clip("各多少瓦，充满多久？","配备66瓦有线充电，","充到显示百分百耗时是49分钟。",
                               "另一个区别是无线。","充电甲给到了25瓦，乙没有。")
        self.model.invoke.side_effect = [message(facts=[]),message(keep=[1,2,3])]
        answer,refs = extract_facts(self.model,ctx,"")
        for fact in ("66瓦","49分钟","无线充电甲给到了25瓦"):
            self.assertIn(fact,answer)
        self.assertEqual(len(refs),4)

    def test_absent_table_column_never_fills_from_other_source(self):
        ctx = self._short_clip("用表格列出续航和速度","续航较好","其他方面")
        ctx.dimensions = ("续航","速度")
        self.model.invoke.side_effect = [
            message(续航=[{"text":"续航较好","ids":[1]}],速度=None),
            message(keep=[1,2]),
        ]
        self.assertIsNone(extract_facts(self.model,ctx,""))

    def test_verified_table_avoids_duplicate_synthesis(self):
        self.ctx.question = "把三段视频的续航、拍照整理成三行表格"
        self.ctx.dimensions = ("续航","拍照")
        results = [(Mock(evidence=[ref],compact_comparison=True),"续航：稳定") for ref in self.refs]
        answer = combine_videos(self.model,self.ctx,self.rows,{1:"甲",2:"乙",3:"丙"},results,None,[])
        self.assertEqual(len(answer.splitlines()),5)
        self.assertEqual(answer.count("未核实"),3)
        self.model.invoke.assert_not_called()

    def test_empty_supplement_does_not_erase_verified_observation(self):
        self.model.invoke.side_effect = [message(missing=[{"video":1,"question":"补充场景"}])]
        a = Mock(evidence=self.refs[:1])
        result = combine_videos(self.model, self.ctx, self.rows, {1:"场景",3:"场景"},
                                [(a,"路灯下有偏色"), (Mock(evidence=[]),"")],
                                Mock(return_value=(a,"本次补查未能核实",None)), [])
        self.assertIn("路灯下有偏色", result)
        self.assertNotIn("补查未能核实", result)
        self.assertEqual(self.model.invoke.call_count,1)

    def test_supplement_conflict_cannot_enter_synthesis(self):
        self.model.invoke.side_effect = [message(missing=[{"video":1,"question":"补充时长"}]),
                                         message(compatible=False)]
        a, b = Mock(evidence=self.refs[:1]), Mock(evidence=self.refs[2:])
        refs = []
        result = combine_videos(self.model, self.ctx, self.rows, {1:"时长",3:"时长"},
                                [(a,"甲十分钟"), (b,"丙五分钟")],
                                Mock(return_value=(a,"甲五分钟",None)), refs)
        self.assertIn("暂不做跨片归纳", result)
        self.assertNotIn("甲十分钟", result)
        self.assertNotIn("甲五分钟", result)
        self.assertEqual([r["item"] for r in refs], [3])

    def test_explicit_targets_override_history_and_reject_dropped_video(self):
        plan = message(mode="compare", targets=[1,2], inherit_comparison=True)
        self.model.invoke.return_value = plan
        for query, expected in (("那续航呢？",(1,3)), ("比较视频2和3",(2,3))):
            turn = plan_turn(self.agent.model, query, [SystemMessage(content=""),HumanMessage(content="清单")],
                             comparison={"targets":[1,3],"question":"比较"})
            self.assertEqual(turn.targets, expected)
        raw = message(comparison=[{"video":1,"question":"第一部"},{"video":2,"question":"第二部"}])
        self.assertEqual(parse_plan(raw.content,self.ctx.question,self.ctx), ([],{}))

    def test_recheck_is_not_a_chat_turn(self):
        self.model.invoke.return_value = message(mode="feedback", basis="video", recheck=True,
                                                 query="续航测试", video=1, reference="视频1")
        plan = plan_turn(self.agent.model, "你刚才说的两个数字矛盾，请核对视频1",
                         [SystemMessage(content=""),HumanMessage(content="清单")])
        self.assertEqual((plan.mode, plan.video, plan.show_times), ("fact","1",True))
        self.assertFalse(plan.direct)

    def test_comparison_recheck_never_invalidates_other_sections(self):
        self.ctx.refs["S1"] = self.refs[0]
        self.ctx.seen["S1"] = Cue("S1",0,1,"实测60秒")
        self.ctx.visible = {"S1"}
        self.agent.evidence = self.refs[:1]
        self.agent.plan = TurnPlan("fact", recheck=True)
        sections = {str(r.id):{"task":str(r.task_id),"answer":text}
                    for r,text in zip(self.rows, ["实测30秒","其他内容","其他结论"],strict=True)}
        memory = SimpleNamespace(visible_turns=(),last_comparison=(uuid4(), sections), policy=Mock())
        self.model.invoke.return_value = message(relation="conflict",index=1,old="实测30秒",new="实测60秒",replace=True)
        self.assertIn("更正",reconcile(self.agent,memory,"实测60秒"))
        self.assertIsNone(self.agent.correction)
        self.assertNotIn("其他内容", self.model.invoke.call_args.args[0][-1].content)
        self.ctx.visible.clear()
        self.model.reset_mock()
        self.assertEqual(reconcile(self.agent,memory,"实测60秒"),"实测60秒")
        self.model.invoke.assert_not_called()

    def test_reconcile_requires_verified_task_and_exact_quotes(self):
        old_id = uuid4()
        prior = SimpleNamespace(id=old_id, answer="测得耗时30秒", scope=[self.rows[0].id],
                                invalidated=False, evidence=self.refs[:1])
        memory = SimpleNamespace(visible_turns=(prior,), last_comparison=None, policy=Mock())
        self.ctx.refs["S1"] = self.refs[0]
        self.ctx.seen["S1"] = Cue("S1",0,1,"实际测得耗时60秒")
        self.ctx.visible = {"S1"}
        self.agent.evidence = self.refs[:1]
        self.agent.plan = TurnPlan("fact")
        answer = "测得耗时60秒"
        verdict = {"relation":"conflict", "index":1, "old":prior.answer, "new":answer, "replace":True}
        self.model.invoke.return_value = message(**verdict)
        self.assertIn("更正", reconcile(self.agent,memory,answer))
        self.assertEqual(self.agent.correction,str(old_id))
        self.model.invoke.return_value = message(**dict(verdict, old="虚构的旧回答"))
        self.assertEqual(reconcile(self.agent,memory,answer),answer)
        self.assertIsNone(self.agent.correction)
        self.agent.plan=replace(self.agent.plan,recheck=True)
        self.model.invoke.return_value = message(**dict(verdict, relation="different"))
        self.assertIn("条件不同",reconcile(self.agent,memory,answer))
        self.assertIsNone(self.agent.correction)
        prior.evidence=[dict(self.refs[0],task_id="stale")]
        self.model.reset_mock()
        self.assertEqual(reconcile(self.agent,memory,answer),answer)
        self.model.invoke.assert_not_called()
