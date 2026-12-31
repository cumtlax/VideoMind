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

    def test_missing_or_unverifiable_basis_never_reaches_final_review(self):
        from videomind.core.assembly import synthesize

        self.model.invoke.return_value = message(analysis="未核实的数字")
        answer = synthesize(self.model,"比较",{1:"甲的实验",3:"丙的实验"})
        self.assertNotIn("未核实的数字",answer)
        self.model.invoke.assert_called_once()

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
