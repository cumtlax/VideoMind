"""只用模拟模型测试取证、上下文裁剪、语义复核和重试。"""

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.claims import validate
from videomind.core.evidence import check_answer, visible_sources
from videomind.generation.overview import verify
from videomind.runtime.model import MeteredModel, Usage
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def reply(answer, *keys):
    return AIMessage(content=json.dumps({"answer": answer, "sources": [{"id": k} for k in keys]}))


def verdict(value):
    return AIMessage(content=json.dumps({"verdict": value}))


def read(key):
    return AIMessage(
        content="",
        tool_calls=[{"id": "read" + key, "name": "get_video_content", "args": {"video_id": key}}],
    )


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            SessionVideo(
                uuid4(),
                title,
                30000,
                uuid4(),
                "READY",
                "READY",
                1,
                1,
                None,
                [[0, 30000]],
                "LOCAL",
                False,
            )
            for title in ["连接池", "超时"]
        ]
        self.ctx = ToolContext(uuid4(), self.rows[0].id)
        self.ctx.videos = lambda: self.rows
        self.model = Mock()
        self.calls = self.model.bind_tools.return_value.invoke
        self.model.invoke.return_value = verdict("supported")
        self.agent = VideoAgent(self.model, self.ctx)
        self.records = self.enterContext(patch("videomind.context.session.SegmentRepository.evidence"))
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 8000, "最多20个连接，不允许重试。")]

    def followup(self, question, *replies, prior="怎么设置？", answer="还没能确认。"):
        memory = Mock(previous_question=prior, visible=set(), visible_turns=())
        memory.build.return_value = ([
            HumanMessage(content=prior, id="vm-q-0"),
            AIMessage(content=answer, id="vm-a-0"),
        ], "")
        self.model.invoke.side_effect = [
            r if isinstance(r, AIMessage) else AIMessage(content=json.dumps(r, ensure_ascii=False))
            for r in replies
        ]
        self.agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        return self.agent.ask(question, memory=memory)

    def test_history_request_reads_failed_user_turn_without_model(self):
        from videomind.context.builder import History
        memory = Mock(spec=History, before=None, store=Mock())
        memory.store.history_text.return_value = "请按顺序整理旅行路线。"
        self.agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        text = self.agent.ask("我刚才让你做的是什么？只复述我的要求。", memory=memory)
        self.assertEqual(text, "请按顺序整理旅行路线。")
        memory.store.history_text.assert_called_once_with(-1, "USER", None)
        self.model.invoke.assert_not_called()

    def test_duration_comparison_uses_metadata_only(self):
        text = self.followup("这个视频比40分钟还长，对吗？请给我实际时长并直接判断。")
        self.assertIn("00:00:30", text)
        self.assertIn("短", text)
        self.model.invoke.assert_not_called()
        self.records.assert_not_called()

    def test_chinese_video_numbers_take_precedence(self):
        from videomind.core.planner import exact_history, explicit_targets
        self.assertEqual(explicit_targets("第一和第三个视频有什么不同？"), (1, 3))
        self.assertEqual(explicit_targets("视频二和视频三"), (2, 3))
        self.assertEqual(explicit_targets("第二个视频主要在哪些场景实拍？"), (2,))
        self.assertEqual(explicit_targets("视频一共多长？第一个例子是啥？"), ())
        self.assertEqual(explicit_targets("第二段里原神测试的温度是多少？红米和 iQOO 呢？"), (2,))
        self.assertEqual(explicit_targets("只比较第一段和第三段，它们对影像/拍照的看法有什么不同？"), (1, 3))
        self.assertEqual(explicit_targets("第一段视频里是不是提到电池能量密度 910 瓦时每升？"), (1,))
        self.assertEqual(explicit_targets("第一段落大意与第一部分内容"), ())
        self.assertIsNone(exact_history("我刚才让你做的是什么？再给出建议。"))
        self.calls.return_value = reply("最多20个连接", "S0001")
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            self.followup("第二个视频讲了什么参数？", {"mode": "fact", "video": 1, "query": "参数"},
                          verdict("supported"))
        self.assertEqual(self.agent.evidence[0]["video_id"], str(self.rows[1].id))

    def test_standard_video_task_reads_before_answering(self):
        self.calls.return_value = reply("最多20个连接", "S0001")
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("按视频顺序列出操作清单。", {"mode":"standard", "basis":"video"},
                                 verdict("supported"))
        self.assertIn("20", text)
        self.assertEqual(self.calls.call_count, 1)
        self.records.assert_called_once()

    def test_advice_keeps_only_approved_facts_when_analysis_fails(self):
        claims = [{"answer":"最多20个连接", "sources":[{"id":"S0001"}]}]
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("原配置是什么？给我建议", {"mode":"advice","query":"配置"},
                                 {"claims": claims, "advice":"虚构建议A"},
                                 {"facts":True,"analysis":False},
                                 {"advice":"虚构建议B"}, {"facts":True,"analysis":False})
        self.assertIn("20", text)
        self.assertIn("部分", text)
        self.assertNotIn("虚构", text)
        self.assertEqual(len(self.agent.evidence), 1)
        self.assertEqual(self.model.invoke.call_count, 5)

    def test_mixed_claims_discard_invented_number_before_single_review(self):
        self.calls.side_effect = [read("1"), AIMessage(content=json.dumps({"claims": [
            {"answer": "最多20个连接", "sources": [{"id": "S0001"}]},
            {"answer": "最多999个连接", "sources": [{"id": "S0001"}]},
        ]}))]
        text = self.agent.ask("连接池有哪些设置？")
        self.assertIn("部分核实", text)
        self.assertIn("20", text)
        self.assertNotIn("999", text)
        self.assertEqual(self.model.invoke.call_count, 1)
        self.assertEqual(self.calls.call_count, 2)

    def test_analysis_invalid_rewrite_retains_only_reviewed_facts(self):
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("给我原配置和建议", {"mode":"advice","query":"配置"},
                                 {"claims":[{"answer":"最多20个连接","sources":[{"id":"S0001"}]}],
                                  "advice":"未经核准"},
                                 {"facts":True,"analysis":False}, AIMessage(content="bad json"))
        self.assertIn("20", text)
        self.assertNotIn("未经核准", text)
        self.assertEqual(len(self.agent.evidence), 1)

    def test_single_requested_video_cannot_read_another(self):
        self.ctx.requested_video = self.rows[1].id
        self.assertEqual(self.ctx.select().id, self.rows[1].id)
        with self.assertRaises(ValueError):
            self.ctx.select("1")

    def test_duration_equality_and_compound_request(self):
        from videomind.core.planner import duration_check

        self.assertIn("等于", duration_check("第二个视频比30秒长吗？", self.ctx))
        self.assertIsNone(duration_check("这个视频比30秒长吗？还讲了什么？", self.ctx))
        self.assertIn("没有", duration_check("第三个视频比30秒长吗？", self.ctx))

    def test_visual_sampling_covers_both_halves_not_two_early_frames(self):
        self.ctx.vision = True
        self.ctx.touched.add(self.rows[0].id)
        for n,t in enumerate([1000, 6000, 20000]):
            self.ctx.refs[str(n)] = {"type":"FRAME_DESCRIPTION", "start_ms":t}
        self.ctx.refs["speech"] = {"type":"ASR", "start_ms":6500}
        executor = Mock()
        from videomind.core.constraints import OutputLimits
        periods=OutputLimits.read("前半段和后半段").ranges(self.rows[0].duration_ms)
        self.agent._prefetch_visual_evidence(executor, [], periods)
        self.assertEqual(executor.prefetch.call_args.args[0]["args"]["timestamps"], [1,20])

    def test_feedback_is_about_assistant_even_if_model_requests_frames(self):
        attempted = AIMessage(content="", tool_calls=[{
            "name": "get_frames", "id": "f1", "args": {"timestamps": [3]},
        }])
        result = self.followup(
            "你漏答了什么？", {"mode": "feedback", "query": "连接池怎么设置？"}, attempted,
            AIMessage(content="上轮没有解释设置步骤。"),
            {"addresses_feedback": True, "attributes_to_video": False},
        )
        self.assertEqual(result, "上轮没有解释设置步骤。")
        self.assertFalse(self.agent.tool_log)
        self.calls.assert_not_called()
        self.records.assert_not_called()
        review_data = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(review_data["previous_reply"], "还没能确认。")
        self.assertEqual(review_data["previous_question"], "怎么设置？")

    def test_response_to_question_mark_can_clarify_without_video(self):
        self.assertEqual(self.followup("？", {"mode": "feedback"}, {"chat": "要解释哪一步？"},
                                       {"addresses_feedback": True, "attributes_to_video": False}), "要解释哪一步？")
        payload = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(payload["previous_reply"], "还没能确认。")
        self.records.assert_not_called()

    def test_feedback_keeps_the_earlier_named_subject_after_a_clarification(self):
        memory = Mock(previous_question="？", visible=set())
        memory.build.return_value = ([
            HumanMessage(content="这个工具是什么？", id="vm-q-1"),
            AIMessage(content="这是连接池。", id="vm-a-1"),
            HumanMessage(content="？", id="vm-q-0"),
            AIMessage(content="哪一步需要解释？", id="vm-a-0"),
        ], "")
        self.model.invoke.side_effect = [
            AIMessage(content='{"mode":"feedback","query":"工具的用法"}'),
            AIMessage(content="我换个说法，连接池用来复用连接。"),
            AIMessage(content='{"addresses_feedback":true,"attributes_to_video":false}'),
        ]
        agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        text = agent.ask("你怎么不回答？", memory=memory)
        sent = self.model.invoke.call_args_list[1].args[0]
        self.assertIn("这是连接池。", [m.content for m in sent if m.id == "vm-a-1"])
        self.assertIn("连接池", text)
        self.assertFalse(agent.evidence)
        self.records.assert_not_called()

    def test_feedback_rejects_attributing_general_steps_to_video(self):
        text = self.followup(
            "为什么一直没讲？", {"mode": "feedback"},
            AIMessage(content="视频中的原始步骤是先压测。"),
            {"addresses_feedback": True, "attributes_to_video": True},
            AIMessage(content="我的通用建议是先压测。"),
            {"addresses_feedback": True, "attributes_to_video": False},
        )
        self.assertEqual(text, "我的通用建议是先压测。")
        self.records.assert_not_called()

    def test_fact_followup_does_not_inherit_previous_judgment(self):
        self.calls.side_effect = [
            AIMessage(content='{"opinion":"我不推荐。"}'),
            reply("最多20个连接", "S0001"),
        ]
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("视频里设了几个连接？", {"mode": "fact", "query": "连接数"},
                                 verdict("supported"), prior="你赞成吗？", answer="我不推荐。")
        self.assertEqual(text, "最多20个连接")
        self.records.assert_called_once()

    def test_advice_review_does_not_accept_invented_video_fact(self):
        data = {"claims": [{"answer": "上限是99个连接", "sources": [{"id": "S0001"}]}],
                "advice": "建议先从5个开始。"}
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("给我建议", {"mode": "advice", "query": "连接数"}, data, data, data)
        self.assertNotIn("99", text)
        self.assertFalse(self.agent.evidence)
        self.records.assert_called_once()

    def test_general_advice_after_failed_citations_cannot_reuse_unverified_details(self):
        invalid = {"claims": [{"answer": "允许999个连接", "sources": [{"id": "S0001"}]}],
                   "advice": "直接照搬。"}
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            result = self.followup(
                "我想自己配，给点建议", {"mode": "advice", "query": "连接池"},
                invalid, invalid, {"advice": "通用建议：先测峰值并发。"}, {"facts": True, "analysis": True},
            )
        self.assertEqual(result, "通用建议：先测峰值并发。")
        self.assertFalse(self.agent.evidence)
        final_prompt = "\n".join(m.content for m in self.model.invoke.call_args_list[-2].args[0])
        self.assertNotIn("999", final_prompt)
        self.assertNotIn("最多20个连接", final_prompt)
        self.assertEqual(json.loads(self.model.invoke.call_args.args[0][-1].content)["claims"], [])

    def test_conditional_opinion_only_on_verified_recovery_without_video_claims(self):
        invalid = {"claims": [], "opinion": "片中允许999次。"}
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup(
                "这样对吗？", {"mode": "opinion", "query": "重试"}, invalid, invalid,
                {"opinion": "如果你指的是无限重试，我不赞成，因为故障可能被放大。"},
                {"facts": True, "analysis": True},
            )
        self.assertIn("条件性评价", text)
        self.assertNotIn("999", text)
        self.assertFalse(self.agent.evidence)
        with self.assertRaises(ValueError):
            check_answer(self.model, "这样对吗？", {"opinion": "无依据。"}, self.ctx, mode="opinion")
        self.model.invoke.side_effect = [AIMessage(content='{"facts":false,"analysis":true}')]
        with self.assertRaises(ValueError):
            check_answer(self.model, "这样对吗？", {"opinion": "视频中如此。"}, self.ctx, mode="opinion", final=True)

    def test_explicit_history_and_outside_point(self):
        from videomind.core.planner import exact_history
        self.assertEqual(exact_history("我刚才问你的第一个问题是什么？请复述原句。"), 1)
        self.assertEqual(exact_history("我上一个问题是什么？"), -1)
        self.assertIsNone(exact_history("视频里第一个问题是什么？"))
        answer = self.followup("视频第 40 分钟在讲什么？", {"mode":"fact","query":"课程"})
        self.assertIn("不在可播放范围", answer)
        self.records.assert_not_called()

    def test_user_reasoning_does_not_require_video_quotes(self):
        answer = self.followup("把目标换成 4", {"mode":"reasoning","basis":"dialogue","query":"误填"},
                               AIMessage(content="插入索引 2。"), prior="在 [1,3,5] 查找 5", answer="无关的旧结论")
        self.assertIn("索引 2", answer)
        prompt = str(self.model.invoke.call_args.args[0])
        self.assertIn("[1,3,5]", prompt)
        self.assertNotIn("无关的旧结论", prompt)
        self.assertFalse(self.agent.evidence)
        self.records.assert_not_called()

    def test_video_premise_still_requires_sources(self):
        from videomind.core.planner import _normalize_plan

        plan = _normalize_plan({"mode":"reasoning","basis":"video"}, "老师如何推导？", [])
        self.assertEqual(plan.route, "video")
        self.assertTrue(plan.query)

    def test_model_requests_both_artifacts_without_literal_keywords(self):
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{"id":"a","name":"extract_example","args":{
                "algorithm":"permutations", "variant":"used_array", "nums":[3,1], "user_input":True}}]),
            AIMessage(content="", tool_calls=[{"id":"b","name":"create_visualization","args":{"candidate_id":"C1"}}]),
            AIMessage(content="排列已完成"),
            AIMessage(content="", tool_calls=[{"id":"c","name":"create_notes","args":{"content":"# 排列"}}]),
            AIMessage(content="两项已完成"),
        ]
        self.followup("用 [3,1] 跑一遍全排列让我能逐步播放，再留份复习材料",
                      {"mode":"standard","artifacts":["note","visualization"]})
        self.assertEqual([d["type"] for d in self.ctx.learning_drafts], ["visualization","note"])
        self.assertEqual(self.calls.call_count, 5)
        self.assertEqual(self.model.invoke.call_count, 1)

    def test_model_can_choose_full_read_instead_of_keyword_search(self):
        self.calls.side_effect = [read(""), reply("最多20个连接", "S0001")]
        with patch("videomind.context.session.search") as search:
            self.followup("连接池上限是多少？", {"mode": "fact", "basis": "video",
                          "subject": "连接池", "query": ""}, verdict("supported"))
        search.assert_not_called()
        self.assertEqual([item["tool"] for item in self.agent.tool_log], ["get_video_content"])

    def test_question_about_features_does_not_create_them(self):
        answer = self.followup("你能生成动画和学习笔记吗？", {"mode":"chat","artifacts":[]},
                               AIMessage(content="可以。"))
        self.assertEqual(answer, "可以。")
        self.assertFalse(self.ctx.learning_drafts)
        self.calls.assert_not_called()

    def test_visualization_route_uses_learning_loop(self):
        from videomind.storage import cache  # noqa: F401 - 保持测试隔离钩子
        memory = Mock(previous_question="演示", visible=set(), visible_turns=())
        memory.build.return_value = ([], "")
        self.model.invoke.side_effect = [
            AIMessage(content=json.dumps({"mode": "standard", "artifacts": ["visualization"], "basis": "independent"}))
        ]
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{
                "id": "x", "name": "extract_example",
                "args": {"algorithm": "binary_search", "variant": "closed",
                         "nums": [2, 4, 8], "target": 4, "source_ids": [], "user_input": True},
            }]),
            AIMessage(content="", tool_calls=[{
                "id": "y", "name": "create_visualization", "args": {"candidate_id": "C1"},
            }]),
            AIMessage(content="已生成 [2, 4, 8] 查找 4 的演示。"),
        ]
        agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        result = agent.ask("演示如何在 [2, 4, 8] 中查找 4", memory=memory)
        self.assertEqual(result, "已生成 [2, 4, 8] 查找 4 的演示。")
        self.assertEqual(
            [item["tool"] for item in agent.tool_log],
            ["extract_example", "create_visualization"],
        )
        draft = self.ctx.learning_drafts[0]
        self.assertEqual(draft["trace"]["spec"]["input"], {"nums": [2, 4, 8], "target": 4})
        self.assertEqual(draft["trace"]["result"], 1)
        self.assertEqual(draft["source_label"], "自定义案例 · 模板演示")
        self.assertNotIn("visualization", draft)
        self.records.assert_not_called()

    def test_knowledge_skips_tools_and_video_history_even_with_stray_query(self):
        answer = self.followup(
            "介绍一下它", {"mode": "knowledge", "query": "误填", "subject": "数据库产品"},
            AIMessage(content="**数据库产品**用于管理数据。"), answer="无关的片中故事",
        )
        self.assertIn("**数据库产品**", answer)
        messages = self.model.invoke.call_args.args[0]
        self.assertNotIn("无关的片中故事", str(messages))
        self.assertNotIn("连接池", str(messages))
        self.assertIn("数据库产品", str(messages))
        self.assertEqual(self.model.invoke.call_count, 2)
        self.model.bind_tools.assert_not_called()
        self.records.assert_not_called()
        self.assertFalse(self.agent.evidence)

    def test_plain_response_rejects_internal_citations_and_retries_once(self):
        bad = AIMessage(content='[{"answer":"虚构","sources":[{"id":"S0001"}]}]')
        answer = self.followup("什么是数据库", [{"mode": "knowledge"}], bad, bad)
        self.assertIn("可读", answer)
        self.assertNotIn("视频", answer)
        self.assertEqual(self.model.invoke.call_count, 3)

    def test_explicit_targets_override_a_one_video_summary(self):
        self.records.side_effect = [
            [(uuid4(), "ASR", 0, 1200, t)] for t in ("连接复用。", "等待超时。")
        ]
        answer = self.followup(
            "分别概括视频1和视频2。", {"mode":"summary", "video":1, "compact":True},
            {"answer":"连接复用。","sources":[{"id":"S0001"}]}, {"verdict":"supported"},
            {"answer":"等待超时。","sources":[{"id":"S0001"}]}, {"verdict":"supported"},
        )
        self.assertIn("视频 1 · 连接池\n连接复用。", answer)
        self.assertIn("视频 2 · 超时\n等待超时。", answer)
        self.assertEqual([r["task_id"] for r in self.agent.evidence], [str(r.task_id) for r in self.rows])

    def test_bound_comparison_keys_must_cover_exact_set(self):
        from videomind.core.planner import plan_comparison

        for data, expected in [
            ({"1":"开头", "2":"结尾"}, {1:"开头", 2:"结尾"}),
            ({"1":"只有一片"}, {}),
            ({"1":"开头","2":"结尾","3":"多余"}, {}),
        ]:
            self.model.invoke.return_value = AIMessage(content=json.dumps(data))
            bound = MeteredModel(self.model, Usage())
            self.assertEqual(plan_comparison(bound, "对比", self.rows, (1,2), bound=True), expected)

    def test_missing_video_prevents_cross_video_synthesis(self):
        from videomind.core.assembly import combine_videos

        row = self.rows[0]
        evidence = [{"video_id":str(row.id), "task_id":str(row.task_id)}]
        results = [(Mock(evidence=evidence), text) for text in ("第一部", "错配的第二部")]
        with patch("videomind.core.assembly.missing_facts", return_value={}), patch(
            "videomind.core.assembly.synthesize"
        ) as combine:
            answer = combine_videos(self.model, self.ctx, self.rows, {1:"甲",2:"乙"}, results, Mock(), [])
        self.assertIn("第一部", answer)
        self.assertNotIn("错配的第二部", answer)
        self.assertIn("暂不做跨片归纳", answer)
        combine.assert_not_called()

    def test_invalid_comparison_never_silently_selects_current(self):
        answer = self.followup("比较视频1和视频7", {"mode":"compare","targets":[1,2]})
        self.assertIn("有效的视频编号", answer)
        self.assertFalse(self.agent.tool_log)

    def test_single_video_summary_executes_once_and_reviews(self):
        answer = self.followup(
            "介绍当前视频", {"mode":"summary", "compact":True},
            {"answer":"最多20个连接。","sources":[{"id":"S0001"}]}, {"verdict":"supported"},
        )
        self.assertEqual(answer, "最多20个连接。")
        self.assertEqual([e["tool"] for e in self.agent.tool_log], ["create_output"])
        self.assertTrue(self.agent.evidence)
        self.assertEqual(self.model.invoke.call_count, 3)

    def test_summary_without_reference_stays_on_active_video(self):
        self.ctx.current_video_id = self.rows[1].id
        self.followup("概括这个视频", {"mode":"summary","video":1,"reference":""},
                      {"answer":"最多20个连接。","sources":[{"id":"S0001"}]}, verdict("supported"))
        self.assertEqual(self.agent.evidence[0]["video_id"], str(self.rows[1].id))

    def test_case_reclassification_respects_user_video_number(self):
        from videomind.core.planner import plan_turn

        question = "视频2里的做法呢？"
        self.model.invoke.return_value = AIMessage(content=json.dumps(
            {"mode":"knowledge", "basis":"video", "video":1, "query":"做法"}))
        result = plan_turn(MeteredModel(self.model, Usage()), question,
                           [None, HumanMessage(content=self.ctx.listing()), HumanMessage(content=question)])
        self.assertEqual((result.mode, result.video), ("fact", "2"))

    def test_detached_question_discards_video_constraints_and_retrieval(self):
        text = self.followup("抛开视频介绍这个产品",
            {"mode":"fact", "basis":"detached", "query":"表格", "subject":"智能助手",
             "premise":"刚才的剧情", "case_detail":True},
            AIMessage(content="可以辅助写作。"), answer="刚才的剧情")
        self.assertIn("写作", text)
        messages = str(self.model.invoke.call_args.args[0])
        self.assertIn("智能助手", messages)
        self.assertNotIn("刚才的剧情", messages)
        self.records.assert_not_called()

    def test_exercise_keeps_only_relevant_conditions(self):
        self.followup("那换成三个数呢？",
            {"mode":"knowledge", "basis":"dialogue", "subject":"组合", "premise":"不能重复选择"},
            AIMessage(content="按升序枚举。"), answer="无关剧情，不能重复选择")
        messages = str(self.model.invoke.call_args.args[0])
        self.assertIn("不能重复选择", messages)
        self.assertNotIn("无关剧情", messages)
        self.records.assert_not_called()

    def test_case_detail_requires_current_evidence_despite_knowledge_prediction(self):
        self.calls.return_value = reply("最多20个连接", "S0001")
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("那这个上限呢？",
                {"mode":"knowledge", "basis":"independent", "case_detail":True, "subject":"连接池",
                 "premise":"连接复用","topic":"连接池"}, verdict("supported"),
                prior="连接池如何配置？", answer="可能有99个。")
        self.assertEqual(text, "最多20个连接")
        self.assertEqual(self.agent.plan.topic, "连接池")
        self.assertEqual(self.agent.plan.mode, "fact")
        self.assertTrue(self.agent.evidence)
        self.records.assert_called_once()

    def test_independent_explanation_needs_no_retrieval(self):
        text = self.followup("复用连接是什么意思", {"mode": "knowledge"},
                             {"knowledge": "重复使用已建立的连接。"}, {"facts": True, "analysis": True})
        self.assertIn("重复使用", text)
        self.records.assert_not_called()

    def test_advice_has_separate_basis_and_practical_steps(self):
        data = {"claims": [{"answer": "上限是20个连接。", "sources": [{"id": "S0001"}]}],
                "advice": "建议先从5个连接开始压测。"}
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup(
                "我也想试试，怎么配置？", {"mode": "advice", "query": "连接池"},
                data, {"facts": True, "analysis": True},
            )
        self.assertIn("视频依据", text)
        self.assertIn("建议先从5个连接", text)
        self.assertEqual([a["tool"] for a in self.agent.tool_log], ["search_video"])
        self.assertEqual(len(self.agent.evidence), 1)
        self.assertNotIn("5个", str(json.loads(self.model.invoke.call_args.args[0][-1].content)["claims"]))

    def test_opinion_requires_verdict_and_not_just_a_caption(self):
        claims = [{"answer": "不允许重试。", "sources": [{"id": "S0001"}]}]
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup(
                "这种设计合理吗？", {"mode": "opinion", "query": "重试"}, {"claims": claims},
                {"claims": claims, "opinion": "视频中不允许重试。"},
                {"facts": True, "analysis": False, "reason": "缺少直接判断"},
                {"claims": [{"answer": "虚构999次", "sources": [{"id": "S0999"}]}],
                 "opinion": "我赞成，能避免放大流量。"},
                {"facts": True, "analysis": True},
            )
        self.assertEqual(text, "我赞成，能避免放大流量。")
        payload = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(payload["claims"][0]["answer"], "不允许重试。")
        self.assertEqual(len(self.agent.evidence), 1)
        self.records.assert_called_once()

    def test_only_visual_questions_can_fall_back_to_a_frame(self):
        from videomind.core.planner import TurnPlan
        self.ctx.touched.add(self.rows[0].id)
        with patch.object(self.agent, "_recover_frame", return_value="画面") as recover:
            for mode in ("chat", "feedback", "standard", "opinion", "advice", "knowledge", "fact"):
                self.agent.plan = TurnPlan(mode)
                self.assertNotEqual(self.agent._finish("同一问题"), "画面")
            recover.assert_not_called()
            self.agent.plan = TurnPlan("visual")
            self.assertNotEqual(self.agent._finish("同一问题"), "画面")
            recover.assert_not_called()
            self.ctx.visible = {"F1"}
            self.ctx.refs["F1"] = {"type":"FRAME"}
            self.agent.evidence = [self.ctx.refs["F1"]]
            self.assertEqual(self.agent._finish("同一问题"), "画面")
            recover.assert_called_once()

    def test_chat_bypass_rejected_then_grounded(self):
        self.calls.side_effect = [
            AIMessage(content='{"chat":"999个连接"}'),
            read("1"),
            reply("最多20个连接", "S0001"),
        ]
        self.model.invoke.side_effect = [verdict("unsupported"), verdict("supported")]
        self.assertEqual(self.agent.ask("视频讲了几个连接？"), "最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_introduction_after_accidental_read(self):
        self.calls.side_effect = [
            read("1"),
            AIMessage(content='{"chat":"我是 VideoMind。"}'),
        ]
        self.model.invoke.return_value = verdict("chat")
        self.assertEqual(self.agent.ask("你好，介绍你自己"), "我是 VideoMind。")
        self.assertFalse(self.agent.evidence)
        self.assertNotIn("20个连接", str(self.model.invoke.call_args))

    def test_visual_evidence_after_caption_reads(self):
        import os

        self.ctx.vision = True
        self.calls.side_effect = [
            read("1"),
            AIMessage(
                content="",
                tool_calls=[{"id": "b", "name": "get_video_content", "args": {"start_ms": 1}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "f", "name": "get_frames", "args": {"timestamps": [2]}}],
            ),
            reply("白板", "F2"),
        ]
        with (
            patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"),
            patch("videomind.core.tools.frame_evidence", return_value=[(2, "白板")]),
        ):
            self.assertEqual(self.agent.ask("画面里有什么"), "白板")
            self.assertEqual(set(self.ctx.seen), {"S0001", "F2"})
        self.assertEqual(self.agent.evidence[0]["type"], "FRAME")

    def test_location_is_derived_from_verified_cue(self):
        self.calls.side_effect = [read("1"), AIMessage(content='{"location":"S0001"}')]
        self.assertEqual(
            self.agent.ask("什么时候提到连接池？"),
            "字幕范围 00:00:00–00:00:08。仅凭这段字幕无法精确到秒。",
        )
        self.assertEqual(self.agent.evidence[0]["end_ms"], 8000)

    def test_location_search_disambiguates_preview_and_multiple_verified_topics(self):
        self.records.return_value = [
            (uuid4(), "ASR", 0, 2500, "今天讲下载和安装。"),
            (uuid4(), "ASR", 5100, 7000, "先开始下载。"),
            (uuid4(), "ASR", 7400, 8900, "点击获取。"),
            (uuid4(), "ASR", 25890, 27000, "接着安装。"),
        ]
        call = {"id": "locate", "name": "search_video", "args": {"query": "下载 安装", "locate": True}}
        data = {"locations": [{"label": "下载", "id": "S0002"}, {"label": "安装", "id": "S0004"}]}
        self.calls.side_effect = [AIMessage(content="", tool_calls=[call]), AIMessage(content=json.dumps(data))]
        with patch("videomind.context.session.search", return_value=Mock(hits=[], status="ok", ranks={})):
            answer = self.agent.ask("下载和安装分别从哪开始？")
        self.assertEqual(answer, "- 下载 · 约 00:05\n- 安装 · 约 00:25")
        checks = json.loads(self.model.invoke.call_args.args[0][1].content)["claims"]
        self.assertEqual(checks[0]["before"], {"S0001": "今天讲下载和安装。"})
        self.assertEqual([r["excerpt"] for r in checks[0]["sources"]], ["先开始下载。", "点击获取。"])
        self.assertEqual(checks[1]["interval"][0], "00:00:25.890")
        self.model.invoke.return_value = AIMessage(content='{"positions":["S0002","S0004"]}')
        late = {"locations": [{"label": "下载", "id": "S0003"}, data["locations"][1]]}
        adjusted, refs = check_answer(self.model, "各自从哪开始？", late, self.ctx)
        self.assertEqual(answer, adjusted)
        self.assertEqual(refs[0]["start_ms"], 5100)
        self.model.invoke.return_value = AIMessage(content='{"positions":[null,"S0004"]}')
        answer, refs = check_answer(self.model, "各自从哪开始？", data, self.ctx)
        self.assertNotIn("下载", answer)
        self.assertIn("其余位置暂未核实", answer)
        self.assertEqual([r["start_ms"] for r in refs], [25890])
        # 相同输入复用已核验的位置。另起核验范围，再独立测试伪造引用。
        calls = self.model.invoke.call_count
        self.assertEqual(check_answer(self.model, "各自从哪开始？", data, self.ctx), (answer, refs))
        self.assertEqual(self.model.invoke.call_count, calls)
        self.ctx.review_cache.clear()
        self.model.invoke.return_value = AIMessage(content='{"positions":["S0099","S0004"]}')
        with self.assertRaises(ValueError):
            check_answer(self.model, "各自从哪开始？", data, self.ctx)
        self.ctx.visible.remove("S0001")
        self.model.invoke.return_value = AIMessage(content='{"positions":["S0001","S0004"]}')
        with self.assertRaises(ValueError):
            check_answer(self.model, "各自从哪开始？", data, self.ctx)
        payload = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertNotIn("S0001", payload["timeline"])

    def test_location_rejects_hidden_stale_or_fabricated_timestamp(self):
        self.ctx.read(self.rows[0])
        self.ctx.visible = set()
        item = {"label": "连接池", "id": "S0001"}
        data = {"locations": [item]}
        with self.assertRaises(ValueError):
            check_answer(self.model, "什么时候？", data, self.ctx)
        self.ctx.visible.add("S0001")
        with self.assertRaises(ValueError):
            check_answer(self.model, "什么时候？", {"locations": [dict(item, label="连接池 05:00")]}, self.ctx)
        self.ctx.refs["S0001"]["task_id"] = str(uuid4())
        with self.assertRaises(ValueError):
            check_answer(self.model, "什么时候？", data, self.ctx)
        self.model.invoke.assert_not_called()

    def test_locate_long_timeline_stays_bounded(self):
        rows = [(uuid4(), "ASR", i * 1000, i * 1000 + 900, str(i)) for i in range(200)]
        self.records.return_value = rows
        search = next(t for t in self.agent.tools if t.name == "search_video")
        with patch("videomind.context.session.search", return_value=Mock(hits=[rows[90], rows[12]], status="ok", ranks={})):
            result = search.invoke({"query": "主题", "locate": True})
        self.assertIn("仅命中附近片段", result)
        times = [c.start for c in self.ctx.seen.values()]
        self.assertEqual(times, sorted(times))
        self.assertIn(90, times)
        self.assertIn(12, times)
        self.assertLessEqual(len(times), 14)

    def test_resume_rejected_recovery_cannot_publish_unverified_route(self):
        from videomind.generation.overview import SummaryValidationError
        from videomind.service import generate_answer

        row = self.rows[0]
        self.ctx.pinned = {str(row.id): str(row.task_id)}
        self.ctx.plan_on_resume = True
        self.ctx.touched.add(row.id)
        self.agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        self.calls.return_value = AIMessage(content="", tool_calls=[
            {"id":"s", "name":"create_output", "args":{}},
        ])
        self.model.invoke.side_effect = [
            AIMessage(content='{"mode":"summary"}'),
            reply("去了火车站。", "S0001"),
            verdict("unsupported"),
            AIMessage(content='{"ids":[]}'),
        ]
        memory = Mock(visible_turns=())
        memory.build.return_value = ([], "")
        with patch("videomind.core.tools.reviewed_summary", side_effect=SummaryValidationError()), \
                self.assertRaisesRegex(ValueError, "未获取可核验"):
            generate_answer(self.agent, "按顺序整理实际去过的地方", memory)
        self.assertEqual(self.model.invoke.call_count, 4)
        self.assertFalse(self.agent.evidence)
        self.assertFalse(self.ctx.summaries)

    def test_visible_subtitles_recover_after_initial_empty_answer(self):
        self.calls.side_effect = [read("1"), reply("")]
        self.model.invoke.side_effect = [
            AIMessage(content='{"claims":[{"answer":"最多20个连接","sources":[{"id":"S0001"}]}]}'),
            verdict("supported"),
        ]
        self.assertEqual(self.agent.ask("几个连接"), "最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_incomplete_subtitle_keeps_verified_part_when_repair_is_invalid(self):
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001")]
        self.model.invoke.side_effect = [
            AIMessage(content='{"verdict":"supported","incomplete":true}'),
            AIMessage(content='{"claims":[{"answer":"允许重试","sources":[{"id":"S0001"}]}]}'),
            verdict("unsupported"),
        ]
        answer = self.agent.ask("给出连接上限和重试策略")
        self.assertIn("部分核实", answer)
        self.assertIn("20", answer)
        self.assertNotIn("允许重试", answer)
        self.assertEqual(len(self.agent.evidence), 1)

    def test_partial_semantic_result_excludes_rejected_evidence_and_marks(self):
        self.records.return_value = [
            (uuid4(), "ASR", 0, 1000, "连接池最多20个连接。"),
            (uuid4(), "ASR", 8000, 9000, "不允许重试。"),
        ]
        self.calls.side_effect = [read("1"), AIMessage(content=json.dumps({
            "show_times": True, "claims": [
                {"answer":"最多20个连接", "sources":[{"id":"S0001"}]},
                {"answer":"可以重试", "sources":[{"id":"S0002"}]},
            ]}))]
        self.model.invoke.return_value = AIMessage(content='{"verdict":"partial","keep":[1]}')
        answer = self.agent.ask("连接上限及重试规则？")
        self.assertIn("部分核实", answer)
        self.assertIn("20", answer)
        self.assertNotIn("可以重试", answer)
        self.assertNotIn("00:00:08", answer)
        self.assertEqual([e["start_ms"] for e in self.agent.evidence], [0])

    def test_partial_indices_must_be_unique_in_range_and_single_source(self):
        from videomind.core.evidence import review

        checks = [{"answer":"a", "sources":[{"video":1}]}, {"answer":"b", "sources":[{"video":1}]}]
        for keep in ([0], [3], [True], [1,1], [], [1,2]):
            self.model.invoke.return_value = AIMessage(content=json.dumps({"verdict":"partial","keep":keep}))
            with self.assertRaises(ValueError):
                review(self.model, "问题", checks)
        checks[1]["sources"][0]["video"] = 2
        self.model.invoke.return_value = AIMessage(content='{"verdict":"partial","keep":[1]}')
        with self.assertRaises(ValueError):
            review(self.model, "比较", checks)

    def test_denied_vision_stops_later_frames_but_keeps_text(self):
        import os

        import httpx
        from openai import PermissionDeniedError
        from videomind.core.executor import ToolExecutor

        self.ctx.vision = True
        self.ctx.seen["S0001"] = Cue("S0001",0,1,"文字")
        exc = PermissionDeniedError("no", response=httpx.Response(
            403, request=httpx.Request("POST","https://example.org")), body={"message":"denied"})
        executor = ToolExecutor(self.ctx, self.agent.tools, self.agent.by_name, [], [], None)
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"), patch(
            "videomind.core.tools.frame_evidence", side_effect=exc
        ) as fetch:
            messages = []
            executor.execute([{"name":"get_frames","id":str(n),"args":{"timestamps":[n]}}
                              for n in (1,2,3)], messages)
            self.assertEqual(fetch.call_count,1)
            self.assertIn("访问被拒绝", self.ctx.notice)
            self.assertEqual(len(messages),3)
            self.assertIn("S0001",self.ctx.seen)

    def test_equivalent_reads_share_result_and_call_ids(self):
        from videomind.core.executor import ToolExecutor
        agent = self.agent
        executor = ToolExecutor(self.ctx, agent.tools, agent.by_name, [], [], None)
        calls = [{"name":"get_video_content","id":str(n),"args":args} for n,args in enumerate([
            {}, {"video_id":"1","start_ms":0}, {"video_id":str(self.rows[0].id)}])]
        messages = []
        executor.execute(calls, messages)
        self.records.assert_called_once()
        self.assertEqual([m.tool_call_id for m in messages], ["0","1","2"])

    def test_last_correction_preserves_only_independently_reviewed_facts(self):
        result = AIMessage(content=json.dumps({"claims": [
            {"answer": "最多20个连接", "sources": [{"id": "S0001"}]},
            {"answer": "可以重试999次", "sources": [{"id": "S0001"}]},
        ]}))
        self.calls.side_effect = [read("1"), result, result, result]
        self.assertEqual(self.agent.ask("连接数与重试次数？"), "（部分核实）最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)
        self.model.invoke.assert_called_once()
        self.assertNotIn("999", self.model.invoke.call_args.args[0][-1].content)
        self.model.invoke.return_value = verdict("unsupported")
        with self.assertRaises(ValueError):
            check_answer(self.model, "连接数？", json.loads(result.content), self.ctx, final=True)

    def test_recommendation_requires_real_title(self):
        self.calls.side_effect = [
            AIMessage(content='{"recommend":"2","topic":"虚构话题"}'),
            AIMessage(content='{"recommend":"1","topic":"连接池"}'),
        ]
        self.assertIn("《连接池》", self.agent.ask("想学连接池，推荐哪一个？"))
        self.records.assert_not_called()

    def test_exercise_context_only_for_standalone_reasoning(self):
        from videomind.core.evidence import review

        previous = {"question": "出一道练习题", "answer": "从六个元素中任选三个"}
        self.model.invoke.return_value = AIMessage(content='{"facts":true,"analysis":true}')
        review(self.model, "答案呢", [], previous=previous, analysis={"knowledge": "20 种"})
        payload = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(payload["exercise_context"], previous["answer"])
        self.assertEqual(payload["previous_question"], previous["question"])

    def test_compare_duration_keeps_milliseconds_and_orders_by_length(self):
        from dataclasses import replace

        self.rows[:] = [
            replace(self.rows[0], duration_ms=271680),
            replace(self.rows[1], duration_ms=466581),
        ]
        tool = self.agent.by_name["load_video"]
        for args in ({"video_id": "all"}, {"video_id": "2", "compare_to": "1"}):
            text = tool.invoke({"action": "duration", **args})
            self.assertIn("03:14.901", text)
            self.assertIn("3 分 15 秒", text)
            self.assertIn("《超时》更长", text)
        self.rows[0] = replace(self.rows[0], duration_ms=None)
        self.assertIn("暂时无法计算", tool.invoke({"action": "duration", "video_id": "all"}))
        self.records.assert_not_called()

    def test_frame_binding_requires_matching_visible_task_time_and_observation(self):
        from videomind.core.evidence import bind_frame

        seen = {
            "S0001": Cue("S0001", 9, 9.001, "白板"),
            "F2": Cue("F2", 9, 9, "画面描述：白板"),
        }
        meta = {"video_id": "v", "task_id": "t", "start_ms": 9000}
        for change in (
            {"task_id": "other"},
            {"video_id": "other"},
            {"start_ms": 9100},
            {},
        ):
            refs = {
                "S0001": dict(meta, type="FRAME_DESCRIPTION"),
                "F2": dict(meta, type="FRAME", **change),
            }
            ref = {"id": "S0001"}
            bind_frame(ref, seen, refs)
            self.assertEqual(ref["id"], "S0001" if change else "F2")
        for invalid in (
            {"S0001": seen["S0001"]},
            dict(seen, F2=Cue("F2", 9, 9, "黑板")),
        ):
            ref = {"id": "S0001"}
            bind_frame(ref, invalid, refs)
            self.assertEqual(ref["id"], "S0001")

    def test_half_labels_cannot_swap_verified_observations(self):
        self.ctx.question = "前半段、后半段分别做什么？"
        row = self.rows[0]
        self.ctx.touched.add(row.id)
        for key, time, value in (("F1", 2, "制砖"), ("F2", 22, "砌墙")):
            self.ctx.seen[key] = Cue(key,time,time,value)
            self.ctx.record(row,key,"FRAME",time*1000,time*1000)
        self.ctx.visible = {"F1","F2"}
        claims = [{"answer":"前半段砌墙","sources":[{"id":"F2"}]},
                  {"answer":"后半段制砖","sources":[{"id":"F1"}]}]
        with self.assertRaisesRegex(ValueError,"区间与引用时间不符"):
            check_answer(self.model,self.ctx.question,{"claims":claims},self.ctx)

    def test_spatial_claim_requires_direct_frame_not_screen_label(self):
        from videomind.core.evidence import _source_checks

        self.ctx.question = "瓶子相对位置如何？"
        self.ctx.record(self.rows[0], "S1", "OCR", 1000, 1000)
        seen = {"S1":Cue("S1", 1, 1, "瓶子")}
        with self.assertRaisesRegex(ValueError, "空间位置"):
            _source_checks(self.ctx, {"answer":"在右侧","sources":[{"id":"S1"}]}, seen, False)

    def test_channel_inventory_does_not_claim_silence_from_sparse_asr(self):
        self.records.return_value = [
            (uuid4(),"ASR",0,500,"The."),
            (uuid4(),"FRAME_DESCRIPTION",2000,2001,"有人在工作"),
            (uuid4(),"OCR",2000,2001,"标签"),
        ]
        answer = self.followup("片中是否有人口头讲解？请把环境声、字幕和口述分开说明。",
                               {"mode":"fact","query":"口述","inventory":True})
        self.assertIn("无法据此确认",answer)
        self.assertIn("环境声",answer)
        self.assertIn("独立字幕",answer)
        self.assertEqual(self.model.invoke.call_count,1)
        self.calls.assert_not_called()
        self.assertEqual({r["type"] for r in self.agent.evidence}, {"ASR","OCR","FRAME_DESCRIPTION"})

    def test_protocol_error_is_not_repeated_until_step_limit(self):
        bad = AIMessage(content="",invalid_tool_calls=[{"name":"bad","args":"{","id":"bad","error":"invalid"}])
        self.calls.return_value = bad
        result = self.agent.ask("核实视频")
        self.assertEqual(self.calls.call_count,2)
        self.assertFalse(self.agent.evidence)
        self.assertNotIn("invalid",result)

    def test_ambiguous_spatial_claim_uses_one_full_review(self):
        from videomind.core.evidence import review

        raw = Mock(model_name="qwen4-max",openai_api_base="https://dashscope.aliyuncs.com",extra_body=None)
        raw.invoke.return_value = verdict("supported")
        model = MeteredModel(raw,Usage(2))
        data = [{"answer":"在坑边", "sources":[{"type":"FRAME","start_ms":1000,"excerpt":"砖位于坑边"}]}]
        self.ctx.review_cache = {}
        for _ in range(2):
            review(model,"砖放在什么位置？",data,cache=self.ctx.review_cache)
        self.assertEqual(raw.invoke.call_count,1)
        self.assertNotIn("extra_body",raw.invoke.call_args.kwargs)

    def test_timeout_after_retrieval_does_not_send_another_request(self):
        from videomind.runtime.model import ModelDeadline

        self.calls.side_effect = [read("1"), ModelDeadline("timeout")]
        agent = VideoAgent(MeteredModel(self.model,Usage()),self.ctx)
        agent.ask("采取了什么处理？")
        self.assertEqual(self.calls.call_count,2)
        self.model.invoke.assert_not_called()
        self.assertFalse(agent.evidence)

    def test_frame_retry_must_be_verified_and_visible(self):
        row = self.rows[0]
        self.ctx.seen["F1"] = Cue("F1", 5, 5, "画面描述：桌子")
        self.ctx.record(row, "F1", "FRAME", 5000, 5000)
        self.ctx.touched.add(row.id)
        self.ctx.visible = set()
        self.assertIsNone(self.agent._recover_frame("看到了什么？"))
        self.model.invoke.assert_not_called()
        self.ctx.visible = {"F1"}
        draft = AIMessage(content='{"id":"F1","answer":"桌子"}')
        self.model.invoke.side_effect = [
            draft,
            verdict("unsupported"),
            draft,
            verdict("supported"),
        ]
        self.assertIsNone(self.agent._recover_frame("看到了什么？"))
        self.assertFalse(self.agent.evidence)
        self.assertEqual(self.agent._recover_frame("看到了什么？"), "桌子")
        self.assertEqual(self.agent.evidence[0]["start_ms"], 5000)

    def test_scoped_summary_keeps_session_order_and_distinct_sources(self):
        from videomind.generation.overview import Overview

        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": n,
                    "name": "create_output",
                    "args": {"type": "summary", "video_id": n, "compact": True},
                }
                for n in ("2", "1")
            ],
        )

        def overview(model, cues, question, **kwargs):
            self.assertNotIn("两个视频", question)
            body = cues[0].text
            return Overview(
                body + "\n关键时间点 00:00",
                claims=({"answer": body, "sources": [{"id": "S0001", "quote": body}]},),
            )

        with (
            patch(
                "videomind.core.tools.SegmentRepository.transcript",
                side_effect=[[(uuid4(), "ASR", 0, 1000, t)] for t in ("超时处理", "复用连接")],
            ),
            patch("videomind.core.tools.reviewed_summary", side_effect=overview),
        ):
            result = self.agent.ask("这两个视频分别讲了什么？各用一句话。")
        self.assertEqual(result, "视频 1 · 连接池\n复用连接\n\n视频 2 · 超时\n超时处理")
        self.assertEqual({e["video_id"] for e in self.agent.evidence}, {str(r.id) for r in self.rows})

    def test_original_numbers_and_batched_review(self):
        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "time",
                    "name": "load_video",
                    "args": {"action": "duration", "video_id": "1"},
                }
            ],
        )
        self.model.invoke.side_effect = [
            AIMessage(content='{"issues":[9]}'),
            AIMessage(content='{"issues":[]}'),
        ]
        output = self.agent.ask("逐项回答：" + " ".join(f"{i}. 视频多长？" for i in range(7, 21)))
        lines = output.splitlines()
        self.assertEqual([int(line.split(".")[0]) for line in lines], list(range(7, 21)))
        self.assertIn("一致性检查", lines[2])
        self.assertIn("00:00:30", lines[3])
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_assembly_handles_missing_duplicates_and_conflicts(self):
        from videomind.core.assembly import integrate_answers
        from videomind.core.planner import split_questions

        self.assertEqual(split_questions("他找到食材了吗？为什么没买？"), ("", []))
        result = integrate_answers([(7, "甲"), (7, "甲"), (9, "乙"), (9, "丙")], 7, 3)
        self.assertEqual(result.count("甲"), 1)
        self.assertIn("8. 这一项暂无", result)
        self.assertIn("9. 这一项的结果不一致", result)

    def test_frame_position_must_match_and_duration_needs_evidence(self):
        frame = Cue("F1", 20, 20, "一把刀")
        for text in ("约20秒时手里有刀", "1分20秒时手里有刀", "用刀切20秒"):
            with self.subTest(text=text):
                data = {"answer": text, "sources": [{"id": "F1"}]}
                if text.startswith("约"):
                    self.assertEqual(validate(data, {"F1": frame})[0], text)
                else:
                    with self.assertRaises(ValueError):
                        validate(data, {"F1": frame})

    def test_position_and_conditional_duration_in_same_cue(self):
        quote = "快洗需40分钟。标准洗需要2个小时。"
        sources = {"S1": Cue("S1", 96.76, 120, quote)}
        for text in (
            "1分50秒附近，标准洗需要2小时",
            "标准洗需要40分钟",
            "标准洗需要3小时",
        ):
            claim = {"answer": text, "sources": [{"id": "S1", "quote": quote}]}
            if text.startswith("1分"):
                self.assertEqual(validate(claim, sources, question="标准洗多久？")[0], text)
            else:
                with self.assertRaises(ValueError):
                    validate(claim, sources, question="标准洗多久？")

    def test_summary_failure_does_not_discard_other_video(self):
        from videomind.generation.overview import Overview, SummaryValidationError

        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": k,
                    "name": "create_output",
                    "args": {"type": "summary", "video_id": k},
                }
                for k in ("1", "2")
            ],
        )
        records = [(uuid4(), "ASR", 0, 1000, "介绍超时")]
        overview = Overview(
            "介绍超时",
            claims=(
                {
                    "answer": "介绍超时",
                    "sources": [{"id": "S0001", "quote": "介绍超时"}],
                },
            ),
        )
        with (
            patch(
                "videomind.core.tools.SegmentRepository.transcript",
                return_value=records,
            ),
            patch(
                "videomind.core.tools.reviewed_summary",
                side_effect=[SummaryValidationError("internal claims"), overview],
            ),
        ):
            result = self.agent.ask("分别概括两段视频")
        self.assertIn("介绍超时", result)
        self.assertIn("复核未通过", result)
        self.assertNotIn("internal", result)
        self.assertEqual(self.agent.evidence[0]["video_id"], str(self.rows[1].id))

    def test_batch_verifies_each_answer_and_keeps_good_siblings(self):
        self.ctx.current_video_id = self.rows[1].id
        self.calls.side_effect = [
            read(""),
            reply("最多20个连接", "S0001"),
            read(""),
            *[reply("允许重试", "S0001")] * 2,
            read(""),
            reply("不允许重试", "S0001"),
        ]
        self.model.invoke.side_effect = [
            verdict("supported"),
            verdict("unsupported"),  # 同一份被拒绝的草稿不重复计费
            verdict("supported"),
            AIMessage(content='{"issues":[]}'),
        ]
        result = self.agent.ask("关于连接池：1. 上限？2. 是否重试？3. 限制？")
        self.assertTrue(result.startswith("1. 最多20个连接\n2. 现有资料未能核实"))
        self.assertIn("\n3. 不允许重试", result)
        self.assertEqual([ref["item"] for ref in self.agent.evidence], [1, 3])
        self.assertEqual(self.model.invoke.call_count, 4)
        self.assertEqual(self.calls.call_count, 7)
        self.assertEqual(
            [call.args[1] for call in self.records.call_args_list],
            [self.rows[0].task_id] * 3,
        )

    def test_conflict_repair_verifies_against_visible_sources(self):
        self.calls.side_effect = [
            read("1"),
            reply("上限20", "S0001"),
            read("1"),
            reply("不允许重试", "S0001"),
        ]
        self.model.invoke.side_effect = [
            verdict("supported"),
            verdict("supported"),
            AIMessage(content='{"issues":[1]}'),
            AIMessage(content='{"claims":[{"answer":"最多20个连接","sources":[{"id":"S0001"}]}]}'),
            verdict("supported"),
            AIMessage(content='{"issues":[]}'),
        ]
        result = self.agent.ask("1. 上限？2. 能重试吗？")
        self.assertIn("1. 最多20个连接", result)
        self.assertEqual([r["item"] for r in self.agent.evidence], [1, 2])

    def test_repeated_conflict_only_publishes_verified_subset(self):
        self.calls.side_effect = [
            read("1"),
            reply("最多20个连接", "S0001"),
            read("1"),
            reply("不允许重试", "S0001"),
        ]
        conflict = AIMessage(content='{"issues":[1]}')
        subset = AIMessage(content='{"claims":[{"answer":"上限20","sources":[{"id":"S0001"}]}]}')
        self.model.invoke.side_effect = [
            verdict("supported"),
            verdict("supported"),
            conflict,
            subset,
            verdict("supported"),
            conflict,
            subset,  # 相同事实已核实，局部标记后的批次仍须核对
            AIMessage(content='{"issues":[]}'),
        ]
        result = self.agent.ask("1. 连接数和超时？2. 能重试吗？")
        self.assertIn("（部分核实）上限20", result)
        self.assertIn("2. 不允许重试", result)
        self.assertEqual([r["item"] for r in self.agent.evidence], [1, 2])

    def test_comparison_gaps_are_limited_to_one_per_planned_video(self):
        from videomind.core.planner import missing_facts

        self.model.invoke.return_value = AIMessage(
            content=json.dumps(
                {
                    "missing": [
                        {"video": 2, "question": "补查另一主题"},
                        {"video": 2, "question": "重复"},
                        {"video": 5, "question": "其他会话"},
                    ]
                }
            )
        )
        result = missing_facts(self.model, "比较", {2: "甲", 3: "乙", 4: "丙"}, {2: "部分答案"})
        self.assertEqual(result, {2: "补查另一主题"})

    def test_comparison_uses_real_numbers_and_never_relabels_missing_sources(self):
        self.rows.insert(
            0,
            self.rows[0].__class__(
                uuid4(),
                "其他",
                30000,
                uuid4(),
                "READY",
                "READY",
                1,
                1,
                None,
                [[0, 30000]],
                "LOCAL",
                False,
            ),
        )
        self.calls.return_value = AIMessage(
            content='{"comparison":[{"video":2,"question":"上限？"},{"video":3,"question":"多久？"}]}'
        )
        ask = VideoAgent.ask

        def scoped(agent, question, *args, **kw):
            agent.tool_log = []
            row = agent.context.select()
            self.assertEqual(set(agent.by_name), {"get_video_content", "get_frames", "search_video"})
            with self.assertRaises(ValueError):
                agent.context.select("1")
            if question == "上限？":
                agent.evidence = [{"video_id": str(row.id), "task_id": str(row.task_id)}]
                return "上限20"
            return "暂时无法概括。"

        with patch.object(VideoAgent, "ask", scoped):
            result = ask(self.agent, "比较会话视频2和3")
        self.assertIn("视频 2 · 连接池\n上限20", result)
        self.assertIn("视频 3 · 超时\n本片所问内容暂未核实", result)
        self.assertEqual(self.agent.evidence[0]["item"], 2)
        self.model.invoke.assert_called_once()

    def test_independent_batch_has_bounded_parallelism_and_frame_allowance(self):
        from threading import Barrier

        from videomind.runtime.telemetry import record_steps

        ask = VideoAgent.ask
        barrier = Barrier(3, timeout=4)

        def scoped(agent, question, *args, **kwargs):
            agent.tool_log = []
            if int(question) < 4:
                barrier.wait()
            self.assertGreaterEqual(agent.context.frames_left, 1)
            agent.context.frames_left -= 1
            return question

        plan = {i: {"video": 1, "independent": True} for i in range(5)}
        with (
            patch("videomind.core.planner.plan_batch", return_value=plan),
            patch.object(VideoAgent, "ask", scoped),
            record_steps(self.ctx.steps),
        ):
            result = ask(self.agent, "1. 1 2. 2 3. 3 4. 4 5. 5")
        self.assertEqual(result.splitlines(), [f"{i}. {i}" for i in range(1, 6)])
        self.assertEqual(self.ctx.batch_frames, 11)
        self.assertEqual({s["item"] for s in self.ctx.steps if s["stage"] == "subtask"}, set(range(1, 6)))

    def test_synthesis_requires_verified_comparison(self):
        from videomind.core.assembly import synthesize

        self.model.invoke.side_effect = [
            AIMessage(content='{"analysis":"未核实的扩展","basis":{"3":"连接池","4":"超时"}}'),
            AIMessage(content='{"supported":false}'),
            AIMessage(content='{"analysis":"有依据的区别","basis":{"3":"连接池","4":"超时"}}'),
            AIMessage(content='{"supported":true}'),
        ]
        facts = {3: "连接池", 4: "超时"}
        self.assertNotIn("未核实的扩展", synthesize(self.model, "比较", facts))
        self.assertIn("有依据的区别", synthesize(self.model, "比较", facts))

    def test_verification_deduplicates_long_text_not_source_identity(self):
        from videomind.core.evidence import review

        text = "不同视频的相同画面表格" * 30
        claims = [{"answer":str(n), "sources":[{"video":n, "start_ms":n*1000,
                   "type":"OCR","excerpt":text}]} for n in (1,2)]
        review(self.model,"对比两片",claims)
        payload = json.loads(self.model.invoke.call_args.args[0][1].content)
        self.assertEqual(list(payload["passages"].values()),[text])
        for i, claim in enumerate(payload["claims"],1):
            source = claim["sources"][0]
            self.assertEqual((source["video"],source["start_ms"]),(i,i*1000))
            self.assertEqual(payload["passages"][source["excerpt_ref"]],text)
        self.assertEqual(claims[0]["sources"][0]["excerpt"],text)

    def test_review_includes_actual_visual_sampling_points(self):
        from videomind.core.evidence import review

        review(
            self.model,
            "图上有什么",
            [
                {
                    "answer": "蓝色",
                    "sources": [
                        {"type": "FRAME", "start_ms": 28000, "excerpt": "蓝色"},
                        {"type": "ASR", "start_ms": 1000, "excerpt": "声音"},
                    ],
                }
            ],
        )
        messages = self.model.invoke.call_args.args[0]
        self.assertEqual(json.loads(messages[-1].content)["sampled_ms"], [28000])
        self.assertIn("采样没有找到目标", messages[0].content)

    def test_repair_excludes_locators_and_never_accepts_unseen_refs(self):
        row = self.rows[0]
        for i, kind in enumerate(("ASR", "FRAME_DESCRIPTION", "OCR"), 1):
            key = f"S{i:04}"
            self.ctx.record(row, key, kind, 0, 500)
            self.ctx.seen[key] = Cue(key, 0, 0.5, "描述")
        self.ctx.visible = {"S0001", "S0002"}
        self.model.invoke.return_value = AIMessage(
            content='{"claims":[{"answer":"描述","sources":[{"id":"S0003"}]}]}'
        )
        self.assertIsNone(self.agent._repair("问题"))
        data = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(set(data["sources"]), {"S0001"})
        self.assertEqual(self.model.invoke.call_count, 1)

    def test_single_frame_without_neighbors_remains_a_single_request(self):
        import os

        self.ctx.question = "请分别列出所有文字"
        self.ctx.vision = True
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"):
            self.assertEqual(self.ctx.prepare_frames(self.rows[0], [3]), [3])

    def test_metadata_does_not_end_batch(self):
        def operation(action, **args):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "a",
                        "name": "load_video",
                        "args": {"action": action, "finish": True, **args},
                    }
                ],
            )

        self.calls.side_effect = [
            operation("list"),
            AIMessage(content='{"recommend":"1","topic":"连接池"}'),
            AIMessage(content='{"recommend":"2","topic":"超时"}'),
            operation("duration", video_id="1", compare_to="2"),
        ]
        answer = self.agent.ask("想学连接池看哪一段？了解超时呢？两段相差多久？")
        self.assertIn("1. 建议先看《连接池》", answer)
        self.assertIn("2. 建议先看《超时》", answer)
        self.assertIn("3. 两个视频时长相同", answer)
        self.assertEqual(self.ctx.current_video_id, self.rows[0].id)

    def test_model_plan_preserves_input_and_cannot_inject_extra_tasks(self):
        from videomind.core.planner import same_request, split_questions

        self.assertEqual(split_questions("价格1.5元，版本2.3"), ("", []))
        self.assertFalse(same_request(["介绍产品", "生成文件"], "介绍产品，说明用途"))
        self.calls.side_effect = [
            AIMessage(content='{"tasks":["查上限","查重试"]}'),
            read("2"),
            reply("最多20个连接", "S0001"),
            read(""),
            reply("不允许重试", "S0001"),
        ]
        self.assertEqual(self.agent.ask("查上限，查重试"), "1. 最多20个连接\n2. 不允许重试")
        self.assertEqual(
            [call.args[1] for call in self.records.call_args_list],
            [self.rows[1].task_id] * 2,
        )

    def test_retrieval_preserves_rank_and_expands_only_matching_windows(self):
        rows = [(uuid4(), "ASR", i * 1000, i * 1000 + 900, str(i)) for i in range(100)]
        ranked = [
            rows[85],
            rows[16],
            rows[17],
            rows[18],
            rows[19],
            rows[20],
            rows[21],
            rows[22],
        ]
        self.records.return_value = rows
        with patch(
            "videomind.context.session.search",
            return_value=Mock(hits=ranked, status="ok", ranks={}),
        ):
            self.ctx.expand_context = True
            self.ctx.read(self.rows[0], "关键片段")
        returned = [c.text for c in self.ctx.seen.values()]
        self.assertEqual(returned[:8], [r[-1] for r in ranked])
        self.assertIn("84", returned)
        self.assertIn("86", returned)
        self.assertNotIn("50", returned)
        self.assertEqual(len(set(returned)), len(returned))
        self.assertLessEqual(len(returned), 14)
        self.records.assert_called_once()

    def test_duration_metadata_needs_no_captions(self):
        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "time",
                    "name": "load_video",
                    "args": {"action": "duration", "video_id": "all"},
                }
            ],
        )
        answer = self.agent.ask("两个视频分别有多长？")
        self.assertEqual(answer.count("00:00:30"), 2)
        self.records.assert_not_called()
        self.model.invoke.assert_not_called()

    def test_outside_video_never_waits(self):
        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "time",
                    "name": "get_video_content",
                    "args": {"start_ms": 600000, "end_ms": 601000},
                }
            ],
        )
        result = self.agent.ask("第十分钟在讲什么？")
        self.assertIn("不在可播放范围", result)
        self.assertIn("00:00:30", result)
        self.records.assert_not_called()

    def test_visual_permission_notice_after_switch(self):
        from videomind.runtime.telemetry import record_steps

        self.calls.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "s",
                        "name": "load_video",
                        "args": {"action": "switch", "video_id": "2"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "f", "name": "get_frames", "args": {"timestamps": [8]}}],
            ),
        ]
        with (
            patch("videomind.core.tools.TaskRepository.select_video"),
            record_steps(self.ctx.steps),
        ):
            answer = self.agent.ask("第二段视频8秒画面是什么？")
        self.assertIn("画面分析", answer)
        self.assertEqual(self.ctx.steps[-1]["reason"], answer)
        self.assertFalse(self.agent.evidence)

    def test_video_inventory_finishes_without_subtitle_search(self):
        self.calls.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "list",
                    "name": "load_video",
                    "args": {"action": "list", "finish": True},
                }
            ],
        )
        result = self.agent.ask("目前一共解析了哪些视频了")
        self.assertIn("已解析完成 2 个", result)
        self.assertIn("连接池 · 00:00:30 · 当前视频", result)
        self.assertIn("2. 超时", result)
        self.assertNotIn("video_id", result)
        self.calls.assert_called_once()
        self.records.assert_not_called()
        self.model.invoke.assert_not_called()

    def test_inventory_uses_real_status_instead_of_chat_guess(self):
        from dataclasses import replace

        self.rows[1] = replace(self.rows[1], status="PARTIAL")
        self.calls.return_value = AIMessage(content='{"chat":"有八个视频"}')
        self.model.invoke.return_value = verdict("video_list")
        result = self.agent.ask("目前一共解析了哪些视频了")
        self.assertIn("已解析完成 1 个", result)
        self.assertIn("部分已解析", result)
        self.assertNotIn("八个", result)
        self.records.assert_not_called()
        self.rows.clear()
        self.assertEqual(self.agent.ask("有多少视频"), "当前会话还没有视频。")

    def test_listing_before_content_still_requires_evidence(self):
        self.calls.side_effect = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "list",
                        "name": "load_video",
                        "args": {"action": "list", "finish": False},
                    }
                ],
            ),
            read("1"),
            reply("最多20个连接", "S0001"),
        ]
        self.assertEqual(self.agent.ask("先查清单，再说第一段视频里有几个连接"), "最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)

    def test_introduction_after_listing(self):
        self.calls.side_effect = [
            AIMessage(
                content="",
                tool_calls=[{"id": "list", "name": "load_video", "args": {"action": "list"}}],
            ),
            AIMessage(content='{"chat":"我是 VideoMind。"}'),
        ]
        self.model.invoke.return_value = verdict("chat")
        self.assertEqual(self.agent.ask("介绍一下自己"), "我是 VideoMind。")

    def test_chat_after_read_cannot_claim_video_facts(self):
        self.calls.side_effect = [
            read("1"),
            AIMessage(content='{"chat":"允许重试"}'),
            reply("不允许重试", "S0001"),
        ]
        self.model.invoke.side_effect = [verdict("unsupported"), verdict("supported")]
        self.assertEqual(self.agent.ask("允许重试吗"), "不允许重试")

    def test_opinion_separated_from_verified_claims(self):
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 8000, "有警察穿制服直播带货。")]
        data = {
            "claims": [{"answer": "警察穿制服直播带货。", "sources": [{"id": "S0001"}]}],
            "opinion": "我担心公众会把制服当成商品背书。",
        }
        self.calls.side_effect = [read("1"), AIMessage(content=json.dumps(data))]
        self.model.invoke.return_value = AIMessage(content='{"facts":true,"analysis":true}')
        answer = self.agent.ask("请你评价这种现象")
        self.assertEqual(answer, data["opinion"])
        self.assertEqual(len(self.agent.evidence), 1)
        payload = json.loads(self.model.invoke.call_args.args[0][-1].content)
        self.assertEqual(payload["opinion"], data["opinion"])
        self.assertNotIn(data["opinion"], payload["claims"][0]["answer"])
        self.model.invoke.assert_called_once()

    def test_opinion_cannot_bypass_numeric_checks_or_failed_review(self):
        claim = {"answer": "最多20个连接", "sources": [{"id": "S0001"}]}

        def mixed(fact):
            return AIMessage(content=json.dumps({"claims": [fact], "opinion": "实际有999个连接"}))

        self.calls.side_effect = [
            read("1"),
            mixed(dict(claim, answer="999个连接")),
            mixed(claim),
            mixed(claim),
        ]
        self.model.invoke.side_effect = [
            AIMessage(content='{"facts":true,"analysis":false}'),
            AIMessage(content='{"facts":false,"analysis":true}'),
        ]
        self.assertNotIn("999", self.agent.ask("评价连接池配置"))
        self.assertEqual(self.model.invoke.call_count, 1)  # 重复的被拒草稿直接复用否决结果
        with self.assertRaises(ValueError):
            check_answer(self.model, "评价连接池配置", {"claims":[claim], "opinion":"修改后的观点"}, self.ctx)
        self.assertEqual(self.model.invoke.call_count, 2)
        self.assertFalse(self.agent.evidence)

    def test_standalone_knowledge_and_video_followup(self):
        self.calls.return_value = AIMessage(content='{"knowledge":"连接池通过复用连接减少开销。"}')
        self.model.invoke.return_value = AIMessage(content='{"facts":true,"analysis":true}')
        self.assertIn("复用", self.agent.ask("什么是连接池？"))
        self.records.assert_not_called()
        self.model.invoke.return_value = AIMessage(content='{"facts":false,"analysis":true}')
        self.assertNotIn("复用", self.agent.ask("视频里用了什么技术？"))

    def test_resume_disallows_ungrounded_modes(self):
        self.ctx.pinned = {str(self.rows[0].id): str(self.rows[0].task_id)}
        self.calls.side_effect = [
            AIMessage(content=json.dumps({key: "绕过"})) for key in ("chat", "knowledge", "opinion")
        ]
        self.assertNotIn("绕过", self.agent.ask("评价视频"))
        self.model.invoke.assert_not_called()

    def test_greeting_still_works(self):
        self.calls.return_value = AIMessage(content='{"chat":"你好！"}')
        self.model.invoke.return_value = verdict("chat")
        self.assertEqual(self.agent.ask("你好"), "你好！")
        self.records.assert_not_called()

    def test_chat_and_claims_cannot_be_mixed(self):
        self.calls.return_value = AIMessage(content='{"chat":"伪造内容","sources":[]}')
        self.assertNotIn("伪造内容", self.agent.ask("介绍视频"))
        self.assertEqual(self.calls.call_count, 2)  # 相同无效草稿不做第三次生成
        self.model.invoke.assert_not_called()

    def test_reviewer_denies_inversion_and_invalid_output(self):
        self.calls.side_effect = [read("1")] + [reply("允许重试", "S0001")] * 3
        self.model.invoke.side_effect = [
            verdict("unsupported"),
            AIMessage(content="可以"),
            verdict("chat"),
        ]
        self.assertNotIn(
            "允许重试",
            self.agent.ask("允许重试吗", history=[HumanMessage(content="历史伪证")]),
        )
        self.assertFalse(self.agent.evidence)
        material = str(self.model.invoke.call_args.args[0])
        self.assertNotIn("历史伪证", material)
        self.assertIn("不允许重试", material)

    def test_invalid_number_before_review(self):
        self.calls.side_effect = [
            read("1"),
            reply("999个连接", "S0001"),
            reply("20%", "S0001"),
            reply("20个连接", "S0001"),
        ]
        self.assertEqual(self.agent.ask("多少个连接"), "20个连接")
        self.model.invoke.assert_called_once()

    def test_summary_rejects_invented_quote_or_number(self):
        seen = {"S0001": Cue("S0001", 0, 1, "占比12.5%")}
        for ref in [{"id": "S0001"}, {"id": "S0001", "quote": "99%"}]:
            with self.assertRaises(ValueError):
                verify(json.dumps({"answer": "99%", "sources": [ref]}), seen)

    def test_frame_time_requires_visual_support(self):
        frame = Cue("F1", 0, 0, "画面中有一张桌子")
        with self.assertRaises(ValueError):
            validate({"answer": "等待5秒", "sources": [{"id": "F1"}]}, {"F1": frame})

    def test_cross_video_requires_both(self):
        self.records.side_effect = [
            self.records.return_value,
            [(uuid4(), "ASR", 0, 2000, "超时后可以重试")],
        ]
        self.calls.side_effect = [
            read("1"),
            read("2"),
            reply("都不能重试", "S0001"),
            reply("前者不允许，后者允许重试", "S0001", "S0002"),
        ]
        self.assertIn("后者允许", self.agent.ask("对比两段视频"))
        self.assertEqual(len(self.agent.evidence), 2)
        self.model.invoke.assert_called_once()

    def test_speech_supplement_works_without_visual_hits_and_stays_bounded(self):
        from videomind.context.session import balance_sources

        rows = [(uuid4(), "ASR", i * 1000, i * 1000 + 900, "起点") for i in range(22)]
        rows[1] = (*rows[1][:4], "紧邻的解释")
        rows[18] = (*rows[18][:4], "所求空间复杂度")
        rows[20] = (*rows[20][:4], "空间复杂度" * 200)
        result = balance_sources([rows[0]], rows, "空间复杂度")
        self.assertIn(rows[1], result)
        self.assertIn(rows[18], result)
        self.assertNotIn(rows[20], result)
        self.assertLessEqual(sum(len(r[4]) for r in result[1:]), 640)

    def test_compact_retrieval_preserves_hits_and_recovers_speech(self):
        from videomind.context.session import balance_sources

        hits = [(uuid4(), "OCR", i, i + 1, "文字") for i in range(20)]
        target = (uuid4(), "ASR", 99, 100, "系统启动准备连接池")
        far = (uuid4(), "ASR", 100, 101, "无关说明")
        self.assertEqual(balance_sources(hits[:8], hits + [target, far], "启动准备"), hits[:8] + [target])
        self.assertEqual(
            balance_sources(hits[:1], hits[:2] + [target], "另一个问题"), hits[:2] + [target]
        )
        self.assertEqual(balance_sources([], hits + [target], "启动准备"), [])

    def test_scoped_schema_hides_target_without_mutating_tools(self):
        self.agent.scoped = True
        self.agent.tools = [
            t for t in self.agent.tools if t.name in {"search_video", "get_video_content", "get_frames"}
        ]
        schemas = self.agent._schemas()
        self.assertEqual(len(schemas), 3)
        for tool, schema in zip(self.agent.tools, schemas, strict=True):
            props = schema["function"]["parameters"]["properties"]
            self.assertFalse({"video_id", "video_ids"} & set(props))
            self.assertTrue({"video_id", "video_ids"} & set(tool.args))

    def test_timestamps_stay_with_verified_claims(self):
        self.ctx.visible = {"F1", "F2"}
        for key, t, text in (("F1", 5, "屏幕为蓝色"), ("F2", 10, "屏幕为红色")):
            self.ctx.seen[key] = Cue(key, t, t, text)
            self.ctx.record(self.rows[0], key, "FRAME", t * 1000, t * 1000)
        result, _ = check_answer(
            self.model,
            "画面如何变化？",
            {
                "show_times": True,
                "claims": [
                    {"answer": "蓝色", "sources": [{"id": "F1"}]},
                    {"answer": "红色", "sources": [{"id": "F2"}]},
                ],
            },
            self.ctx,
        )
        self.assertEqual(result, "蓝色 (00:00:05)\n红色 (00:00:10)")

    def test_prefetch_only_accepts_explicit_single_time(self):
        from videomind.core.planner import initial_read

        options = {"at": "01:20", "visual": True, "independent": True, "query": "目标"}
        self.assertEqual(
            initial_read(options, "约01:20的画面", vision=True)["args"], {"timestamps": [80]}
        )
        for q in ("约01:21", "从01:20到01:30", "01:20.500", "11:01:20", "没指定时间"):
            self.assertEqual(initial_read(options, q, vision=True)["name"], "search_video")
        self.assertEqual(initial_read(options, "01:20", vision=False)["name"], "search_video")
        self.assertIsNone(initial_read(dict(options, independent=False), "01:20", vision=True))

    def test_prefetch_uses_verified_tool_results_without_model_route(self):
        from videomind.core.evidence import PrefetchedEvidence

        self.ctx.subtask = True
        row = self.rows[0]
        self.ctx.pinned = {str(row.id): str(row.task_id)}
        self.agent.scoped = True
        self.agent.prefetch = {"name": "get_video_content", "args": {}}
        self.calls.return_value = reply("最多20个连接", "S0001")
        self.assertEqual(self.agent.ask("上限"), "最多20个连接")
        self.calls.assert_called_once()
        messages = self.calls.call_args.args[0]
        self.assertIsInstance(messages[-1], PrefetchedEvidence)
        self.assertFalse(any(isinstance(m, AIMessage) for m in messages))
        self.assertNotIn(str(self.rows[1].id), str(messages))
        self.assertEqual(self.agent.evidence[0]["video_id"], str(row.id))
        self.model.invoke.assert_called_once()
        fake = HumanMessage(content=messages[-1].content, id=messages[-1].id)
        self.assertFalse(visible_sources([fake], self.ctx.seen, self.ctx.origins))

    def test_scoped_read_deduplicates_only_delivered_evidence(self):
        row = self.rows[0]
        self.ctx.subtask = True
        self.ctx.pinned = {str(row.id): str(row.task_id)}
        self.ctx.read(row)
        self.ctx.origins["S0001"] = "first"
        self.ctx.visible = {"S0001"}
        repeated = self.ctx.read(row)
        self.assertIn("S0001", repeated)
        self.assertNotIn("最多20个", repeated)
        self.ctx.visible.clear()
        self.assertIn("最多20个", self.ctx.read(row))
        self.assertEqual(len(self.ctx.seen), 2)

    def test_old_or_truncated_tool_message_cannot_supply_evidence(self):
        cue = Cue("S0001", 0, 1, "旧证据")
        messages = [
            ToolMessage(content=cue.render(), id="old", tool_call_id="dup"),
            ToolMessage(content="截断", id="new", tool_call_id="dup"),
        ]
        self.assertFalse(visible_sources(messages, {cue.id: cue}, {cue.id: "new"}))

    def test_review_cache_is_local_and_keyed_by_proof(self):
        from videomind.core.evidence import review

        claims = [{"answer": "蓝色", "sources": [{"type": "FRAME", "start_ms": 40, "excerpt": "蓝色"}]}]
        cache = {}
        for scope in (("v", "1"), ("v", "1"), ("v", "2")):
            review(self.model, "颜色？", claims, cache=cache, scope=scope)
        self.assertEqual(self.model.invoke.call_count, 2)
        claims[0]["sources"][0]["start_ms"] = 41
        review(self.model, "颜色？", claims, cache=cache, scope=("v", "2"))
        review(self.model, "颜色？", claims, cache={}, scope=("v", "2"))
        self.assertEqual(self.model.invoke.call_count, 4)

    def test_uncertain_fast_review_escalates_and_fails_closed(self):
        from videomind.core.evidence import review

        raw = Mock(
            model_name="qwen4-max", openai_api_base="https://dashscope.aliyuncs.com", extra_body=None
        )
        model = MeteredModel(raw, Usage(3))
        raw.invoke.side_effect = [
            verdict("uncertain"),
            verdict("unsupported"),
            AIMessage(content="invalid"),
        ]
        cache = {}
        with self.assertRaisesRegex(ValueError, "缺乏"):
            review(model, "提问", [], cache=cache)
        self.assertIn("extra_body", raw.invoke.call_args_list[0].kwargs)
        self.assertEqual(raw.invoke.call_args_list[1].kwargs, {})
        with self.assertRaisesRegex(ValueError, "缺乏"):
            review(model, "提问", [], cache=cache)
        self.assertEqual(model.usage.calls, 2)
        with self.assertRaisesRegex(ValueError, "上限"):
            review(model, "另一题", [], cache=cache)
        self.assertEqual(len(cache), 1)

    def test_repair_deduplicates_only_same_item_and_attempt(self):
        self.ctx.visible = {"S0001"}
        with patch("videomind.core.agent.repair_answer", return_value=None) as repair:
            self.agent._repair("问题")
            self.agent._repair("问题")
            repair.assert_called_once()
            self.agent._repair("问题", partial=True)
            self.ctx.visible.add("F2")
            self.agent._repair("问题")
            self.assertEqual(repair.call_count, 3)

    def test_unchanged_batch_review_reuses_flags(self):
        from videomind.core.assembly import review_items

        cache = {}
        self.model.invoke.return_value = AIMessage(content='{"issues":[7]}')
        for answer in ("甲", "甲", "乙"):
            self.assertEqual(review_items(self.model, "题干", ["问题"], [(7, answer)], cache), {7})
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_review_shares_budget(self):
        usage = Usage(3)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("20个连接", "S0001")]
        self.assertEqual(agent.ask("几个连接"), "20个连接")
        self.assertEqual(usage.calls, 3)

    def test_budget_exhaustion_never_releases_draft(self):
        usage = Usage(2)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001")]
        self.assertIn("未取得可核实", agent.ask("几个连接"))
        self.assertFalse(agent.evidence)
        self.model.invoke.assert_not_called()
        self.assertEqual(usage.calls, 2)

    def test_source_replaced_during_review(self):
        from dataclasses import replace

        def change_task(messages):
            self.rows[0] = replace(self.rows[0], task_id=uuid4())
            return verdict("supported")

        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001"), reply("")]
        self.model.invoke.side_effect = change_task
        self.assertIn("证据不足", self.agent.ask("几个连接"))
        self.assertFalse(self.agent.evidence)

    def test_mixed_description_not_grounding(self):
        self.records.return_value += [(uuid4(), "FRAME_DESCRIPTION", 0, 1, "看似20个连接")]
        self.calls.side_effect = [
            read("1"),
            reply("20个连接", "S0001", "S0002"),
            reply(""),
        ]
        self.assertIn("证据不足", self.agent.ask("几个连接"))
        self.assertFalse(self.agent.evidence)
        self.model.invoke.assert_not_called()
