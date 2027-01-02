"""只用模拟模型测试取证、上下文裁剪、来源校验和单次纠正。"""

import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.evidence import check_answer, validate, visible_sources
from videomind.generation.overview import verify
from videomind.rag.hybrid import SearchResult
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
                None,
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
        memory = Mock(previous_question=prior, visible=set())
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

    def test_markdown_comparison_keeps_columns_and_separate_replay_marks(self):
        self.ctx.record(self.rows[0], "S0001", "SUBTITLE", 0, 8000)
        self.ctx.visible = {"S0001"}
        self.ctx.seen["S0001"] = Cue("S0001", 0, 8, "前序传区间，中序判断递增，两者都是线性时间")
        table = "|解法|判断|时间|\n|---|---|---|\n|前序|区间|O(n)|\n|中序|递增|O(n)|"
        data = {"claims": [{"answer": table, "sources": [{"id": "S0001"}]}], "show_times": True}
        answer, evidence = check_answer(self.model, "用表格比较视频中的解法并标明时间", data, self.ctx)
        self.assertTrue(answer.startswith(table + "\n\n("), answer)
        self.assertEqual(len(evidence), 1)

    def test_algorithm_explanation_may_use_a_new_worked_example(self):
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 4000, "每轮搜索范围减半。")]
        self.calls.side_effect = [read("1"), reply("每轮减半。举例：1024 个元素减半 10 次剩 1 个。", "S0001")]
        self.assertIn("1024", self.agent.ask("解释视频中的二分查找"))
        self.assertEqual(len(self.agent.evidence), 1)
        self.model.invoke.assert_not_called()

    def test_quote_cannot_be_invented_or_cut_through_a_number(self):
        seen = {"S1": Cue("S1", 0, 1, "下标是1024。")}
        for quote in ("下标是12", "24", "下标是10", "", False):
            with self.subTest(quote=quote), self.assertRaises(ValueError):
                validate({"answer": "下标", "sources": [{"id": "S1", "quote": quote}]}, seen)

    def test_incomplete_claim_set_is_rejected_as_a_whole(self):
        draft = AIMessage(content=json.dumps({"claims": [
            {"answer":"上限20", "sources":[{"id":"S0001"}]},
            {"answer":"不允许重试", "sources":[{"id":"S0999"}]},
        ]}))
        self.calls.side_effect = [read("1"), draft, draft]
        answer = self.agent.ask("连接池有哪些设置？")
        self.assertNotIn("上限20", answer)
        self.assertFalse(self.agent.evidence)
        self.assertEqual(self.calls.call_count, 3)
        self.model.invoke.assert_not_called()

    def test_invalid_quote_can_be_corrected_once_with_same_tools(self):
        self.calls.side_effect = [read("1"), AIMessage(content=json.dumps({
            "answer": "错误", "sources": [{"id": "S0001", "quote": "错误"}]})),
            reply("最多20个连接", "S0001")]
        self.assertEqual(self.agent.ask("连接上限？"), "最多20个连接")
        self.assertEqual(self.calls.call_count, 3)
        self.assertEqual(len(self.agent.evidence), 1)
        self.model.invoke.assert_not_called()

    def test_visible_wrong_video_cannot_supply_evidence(self):
        self.ctx.read(self.rows[0])
        self.ctx.visible = set(self.ctx.seen)
        self.ctx.requested_video = self.rows[1].id
        with self.assertRaises(ValueError):
            check_answer(self.model, "第二段视频讲了什么", json.loads(reply("连接池", "S0001").content), self.ctx)

    def test_visual_claims_cannot_borrow_another_claims_frame(self):
        row = self.rows[0]
        for key, kind in (("F1", "FRAME"), ("S1", "SUBTITLE")):
            self.ctx.record(row, key, kind, 0, 1000)
            self.ctx.seen[key] = Cue(key, 0, 1, "数组")
        self.ctx.visible = set(self.ctx.seen)
        with self.assertRaises(ValueError):
            check_answer(self.model, "画面", {"claims": [
                {"answer":"数组", "sources":[{"id":"F1"}]},
                {"answer":"箭头", "sources":[{"id":"S1"}]},
            ]}, self.ctx, mode="visual")

    def test_no_generated_frame_quote(self):
        with self.assertRaises(ValueError):
            validate({"answer":"数组", "sources":[{"id":"F1","quote":"虚构文字"}]},
                     {"F1":Cue("F1", 0, 1, "数组")})

    def test_empty_evidence_never_releases_the_draft(self):
        self.calls.side_effect = [read("1"), reply("不应发布")]
        self.assertIn("证据不足", self.agent.ask("视频给了哪些例子？"))
        self.assertFalse(self.agent.evidence)
        self.model.invoke.assert_not_called()

    def test_history_request_reads_failed_user_turn(self):
        from videomind.context.builder import History
        memory = Mock(spec=History, before=None, store=Mock())
        memory.preview.return_value = []
        self.model.invoke.return_value = AIMessage(content='{"mode":"history","history_position":-1}')
        memory.store.history_text.return_value = "请按顺序整理旅行路线。"
        self.agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        text = self.agent.ask("我刚才让你做的是什么？只复述我的要求。", memory=memory)
        self.assertEqual(text, "请按顺序整理旅行路线。")
        memory.store.history_text.assert_called_once_with(-1, "USER", None)
        self.model.invoke.assert_called_once()

    def test_chinese_video_numbers_take_precedence(self):
        from videomind.core.planner import explicit_targets
        self.assertEqual(explicit_targets("第一和第三个视频有什么不同？"), (1, 3))
        self.assertEqual(explicit_targets("视频二和视频三"), (2, 3))
        self.assertEqual(explicit_targets("第二个视频主要在哪些场景实拍？"), (2,))
        self.assertEqual(explicit_targets("视频一共多长？第一个例子是啥？"), ())
        self.assertEqual(explicit_targets("第二段代码中的循环条件？"), ())
        self.assertEqual(explicit_targets("只比较第一段和第三段代码的边界？"), ())
        self.assertEqual(explicit_targets("第一段视频里是不是提到电池能量密度 910 瓦时每升？"), (1,))
        self.assertEqual(explicit_targets("第一段落大意与第一部分内容"), ())
        self.calls.return_value = reply("最多20个连接", "S0001")
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            self.followup("第二个视频讲了什么参数？", {"mode": "fact", "video": 1, "query": "参数"},
                          verdict("supported"))
        self.assertEqual(self.agent.evidence[0]["video_id"], str(self.rows[1].id))

    def test_empty_planner_query_allows_model_to_choose_direct_read(self):
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001")]
        with patch("videomind.context.session.search") as search:
            self.followup("视频里的连接上限是多少？", {"mode": "fact", "basis": "video", "query": ""})
        search.assert_not_called()
        self.assertEqual([e["tool"] for e in self.agent.tool_log], ["get_video_content"])

    def test_standard_video_task_reads_before_answering(self):
        self.calls.return_value = reply("最多20个连接", "S0001")
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup("按视频顺序列出操作清单。", {"mode":"standard", "basis":"video"},
                                 verdict("supported"))
        self.assertIn("20", text)
        self.assertEqual(self.calls.call_count, 1)
        self.records.assert_called_once()

    def test_single_requested_video_cannot_read_another(self):
        self.ctx.requested_video = self.rows[1].id
        self.assertEqual(self.ctx.select().id, self.rows[1].id)
        with self.assertRaises(ValueError):
            self.ctx.select("1")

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
        sent = self.model.invoke.call_args.args[0]
        self.assertIn("还没能确认。", [m.content for m in sent])
        self.assertIn("怎么设置？", [m.content for m in sent])

    def test_response_to_question_mark_can_clarify_without_video(self):
        self.assertEqual(self.followup("？", {"mode": "feedback"}, {"chat": "要解释哪一步？"},
                                       {"addresses_feedback": True, "attributes_to_video": False}), "要解释哪一步？")
        self.assertEqual(self.model.invoke.call_count, 2)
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

    def test_explicit_history_and_outside_point(self):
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

    def test_numbered_learning_request_stays_in_one_tool_loop(self):
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "create_notes", "args": {"content": "# 二分"}, "id": "n"}]),
            AIMessage(content="已整理"),
        ]
        self.followup("1. 解释二分 2. 留一份复习材料", {"mode": "standard", "artifacts": ["note"]})
        self.model.invoke.assert_called_once()
        self.assertEqual(self.ctx.learning_goals, ("note",))
        self.assertEqual([d["type"] for d in self.ctx.learning_drafts], ["note"])
        self.assertNotIn("create_notes", [tool.name for tool in self.agent.tools])

    def test_code_sections_do_not_trigger_cross_video_guard(self):
        from videomind.core.planner import TurnInput

        question = "第一段代码是怎么执行的？第二段代码呢？"
        self.assertEqual(TurnInput.read(question).named, ())
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 1000, "第一段初始化，第二段执行查找。")]
        self.calls.side_effect = [read(""), reply("第一段初始化，第二段执行查找。", "S0001")]
        answer = self.followup(question, {"mode":"standard", "basis":"video", "query":""})
        self.assertIn("初始化", answer)
        self.assertEqual(self.ctx.touched, {self.rows[0].id})
        self.model.invoke.assert_called_once()

    def test_numbered_request_keeps_selected_video_and_one_agent(self):
        from dataclasses import replace
        from videomind.core.planner import PLAN_FIELDS

        self.assertNotIn("split", PLAN_FIELDS)
        self.rows[0] = replace(self.rows[0], title="704二分查找")
        self.rows[1] = replace(self.rows[1], title="46全排列递归树")
        question = "讲全排列那期 1. 初始状态？2. 怎么回溯？3. 退出条件？"
        self.records.return_value = [(uuid4(), "SUBTITLE", 0, 5000, "初始为空，回溯时撤销选择，填满就返回。")]
        self.calls.side_effect = [read(""), reply("1. 初始为空。2. 撤销选择。3. 填满就返回。", "S0001")]
        answer = self.followup(question, {"mode":"standard", "video":2, "reference":"全排列", "query":""})
        self.assertIn("撤销选择", answer)
        self.assertEqual(self.ctx.requested_video, self.rows[1].id)
        self.assertEqual(self.ctx.touched, {self.rows[1].id})
        self.assertEqual(self.agent.evidence[0]["task_id"], str(self.rows[1].task_id))
        self.assertEqual(self.calls.call_args_list[0].args[0][-1].content, question)
        self.model.invoke.assert_called_once()
        self.records.assert_called_once()

    def test_several_read_windows_share_one_answer_and_evidence(self):
        self.records.side_effect = [[(uuid4(), "SUBTITLE", i*5000, i*5000+900, text)]
                                    for i, text in enumerate(("初始化", "选择", "回溯"))]
        self.calls.side_effect = [AIMessage(content="", tool_calls=[{
            "id": str(i), "name": "get_video_content", "args":{"start_ms": i*5000, "end_ms":i*5000+1000}
        }]) for i in range(3)] + [reply("初始化、选择、回溯", "S0001", "S0002", "S0003")]
        answer = self.followup("00:00、00:05、00:10 分别执行了什么？", {"mode":"standard", "query":""})
        self.assertEqual(answer, "初始化、选择、回溯")
        self.assertEqual([r["start_ms"] for r in self.agent.evidence], [0,5000,10000])
        self.assertEqual(self.calls.call_count, 4)
        self.model.invoke.assert_called_once()

    def test_visual_plan_lets_model_request_frames(self):
        import os

        self.ctx.vision = True
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "get_frames", "args": {"timestamps": [2]}, "id": "a"}]),
            reply("白板", "F1"),
        ]
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"), patch(
            "videomind.core.tools.frame_evidence", return_value=[(2, "白板")]
        ) as frames:
            text = self.followup("00:02 画面中有什么？", {"mode": "visual", "point": "00:02"}, verdict("supported"))
        self.assertEqual(text, "白板")
        frames.assert_called_once()
        self.assertFalse(any("指定时间已采样" in str(m.content) for m in self.calls.call_args_list[0].args[0]))

    def test_model_requests_both_artifacts_without_literal_keywords(self):
        self.enterContext(patch("videomind.learning.animation.generate_trace", return_value={"code":{"ref":"AI 生成"}, "total_steps": 2, "result": "2"}))
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{"id":"a","name":"create_visualization","args":{
                "title":"全排列", "approach":"回溯", "origin":"user", "input_quote":"[3,1]"}}]),
            AIMessage(content="排列已完成"),
            AIMessage(content="", tool_calls=[{"id":"c","name":"create_notes","args":{"content":"# 排列"}}]),
            AIMessage(content="两项已完成"),
        ]
        self.followup("用 [3,1] 跑一遍全排列让我能逐步播放，再留份复习材料",
                      {"mode":"standard","artifacts":["note","visualization"]})
        self.assertEqual([d["type"] for d in self.ctx.learning_drafts], ["visualization","note"])
        self.assertEqual(self.calls.call_count, 4)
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
        memory = Mock(previous_question="演示", visible=set())
        memory.build.return_value = ([], "")
        self.model.invoke.side_effect = [
            AIMessage(content=json.dumps({"mode": "standard", "artifacts": ["visualization"], "basis": "independent"}))
        ]
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{
                "id": "x", "name": "create_visualization",
                "args": {"title":"二分", "approach":"闭区间二分", "origin":"user", "input_quote":"[2, 4, 8] 中查找 4"},
            }]),
            AIMessage(content="已生成 [2, 4, 8] 查找 4 的演示。"),
        ]
        agent = VideoAgent(MeteredModel(self.model, Usage()), self.ctx)
        self.enterContext(patch("videomind.learning.animation.generate_trace",
            return_value={"code":{"ref":"AI 生成"}, "total_steps": 2, "spec":{"input":{"example":"[2, 4, 8] 中查找 4"}}, "result":1}))
        result = agent.ask("演示如何在 [2, 4, 8] 中查找 4", memory=memory)
        self.assertEqual(result, "已生成 [2, 4, 8] 查找 4 的演示。")
        self.assertEqual(
            [item["tool"] for item in agent.tool_log],
            ["create_visualization"],
        )
        draft = self.ctx.learning_drafts[0]
        self.assertEqual(draft["trace"]["spec"]["input"], {"example":"[2, 4, 8] 中查找 4"})
        self.assertEqual(draft["trace"]["result"], 1)
        self.assertEqual(draft["source_label"], "用户案例 · AI 动画")
        self.assertNotIn("visualization", draft)
        self.records.assert_not_called()

    def test_chat_keeps_video_titles_and_recent_turns_without_internal_ids(self):
        self.followup("我刚才上传的视频是什么", {"mode":"chat"}, AIMessage(content="连接池"),
                      prior="介绍你自己", answer="我是 VideoMind")
        context = [m.content for m in self.model.invoke.call_args.args[0][1:-1]]
        self.assertIn("连接池", context[0])
        self.assertNotIn(str(self.rows[0].id), context[0])
        self.assertEqual(context[-2:], ["介绍你自己", "我是 VideoMind"])

    def test_paused_demo_does_not_hijack_other_questions(self):
        self.ctx.visualization_context = {"visualization_id":"demo", "method":0, "step":2}
        text = self.followup("我上传的是什么视频", {"mode":"video_list","playback":"ignore"})
        self.assertIn("连接池", text)
        self.assertIsNone(self.ctx.visualization_context)
        self.model.bind_tools.assert_not_called()

    def test_video_list_plan_uses_real_metadata(self):
        answer = self.followup("我刚才上传的视频是什么", {"mode":"video_list"})
        self.assertIn("连接池", answer)
        self.assertEqual(self.model.invoke.call_count, 1)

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

    def test_note_uses_requested_video_without_switching_current(self):
        self.calls.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "create_notes", "args": {"content": "# 复习"}, "id": "n"}]),
            AIMessage(content="已整理"),
        ]
        self.followup("整理第二个视频的笔记", {"mode": "standard", "artifacts": ["note"]})
        draft, = self.ctx.learning_drafts
        self.assertEqual(draft["video_id"], str(self.rows[1].id))
        self.assertEqual(draft["references"][0]["video_id"], draft["video_id"])
        self.assertEqual(self.ctx.current_video_id, self.rows[0].id)

    def test_mixed_summaries_fail_before_either_transcript_is_read(self):
        self.calls.return_value = AIMessage(content="", tool_calls=[
            {"id": key, "name": "create_output", "args": {"video_id": key}} for key in ("1", "2")
        ])
        with patch("videomind.core.tools.SegmentRepository.transcript") as transcript:
            self.assertIn("一次只能分析一个视频", self.agent.ask("总结一下"))
            transcript.assert_not_called()

    def test_joint_summary_cannot_silently_use_first_video(self):
        answer = self.followup("分别概括视频1和视频2。", {"mode":"summary", "video":1})
        self.assertIn("一次只能分析一个视频", answer)
        self.records.assert_not_called()
        self.assertFalse(self.agent.tool_log)

    def test_single_video_attribution_does_not_search_other_videos(self):
        from videomind.core.planner import plan_turn
        self.model.invoke.return_value = AIMessage(content='{"mode":"fact","video":1}')
        plan = plan_turn(MeteredModel(self.model, Usage()), "第一段视频里是不是提到过二分查找？",
                         [AIMessage(content=""), AIMessage(content="清单")])
        self.assertEqual((plan.mode, plan.video), ("fact", "1"))

    def test_decimal_transcript_alone_does_not_trigger_frame_request(self):
        from videomind.core.planner import TurnPlan
        self.ctx.touched.add(self.rows[1].id)
        self.ctx.seen["S1"] = Cue("S1", 160, 166, "运行时间为 5.27 秒")
        self.ctx.refs = {"S1": {"type": "ASR"}}
        executor = Mock()
        self.agent.plan = TurnPlan("fact", video="2")
        self.agent._prefetch_turn("", [], None, [], executor, self.rows, [], [])
        executor.prefetch.assert_not_called()

    def test_recheck_is_not_a_chat_turn(self):
        from videomind.core.planner import plan_turn
        self.model.invoke.return_value = AIMessage(content='{"mode":"feedback","basis":"video","recheck":true}')
        plan = plan_turn(MeteredModel(self.model, Usage()), "请核对视频1的上限",
                         [AIMessage(content=""), AIMessage(content="清单")])
        self.assertEqual((plan.mode, plan.video, plan.show_times), ("fact","1",True))
        self.assertFalse(plan.direct)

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
        self.assertEqual(self.agent.plan.subject, "连接池")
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
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_opinion_requires_verdict_and_not_just_a_caption(self):
        claims = [{"answer": "不允许重试。", "sources": [{"id": "S0001"}]}]
        with patch("videomind.context.session.search", return_value=Mock(
                hits=self.records.return_value, status="ok", ranks={})):
            text = self.followup(
                "这种设计合理吗？", {"mode": "opinion", "query": "重试"}, {"claims": claims},
                {"claims": claims, "opinion": "我赞成，能避免放大流量。"},
            )
        self.assertEqual(text, "我赞成，能避免放大流量。")
        self.assertEqual(self.model.invoke.call_count, 3)
        self.assertEqual(len(self.agent.evidence), 1)
        self.records.assert_called_once()

    def test_chat_bypass_rejected_then_grounded(self):
        self.calls.side_effect = [
            AIMessage(content='{"chat":"999个连接"}'),
            read("1"),
            reply("最多20个连接", "S0001"),
        ]
        self.model.invoke.side_effect = [verdict("unsupported"), verdict("supported")]
        self.assertEqual(self.agent.ask("视频讲了几个连接？"), "最多20个连接")
        self.assertEqual(len(self.agent.evidence), 1)
        self.model.invoke.assert_not_called()

    def test_chat_cannot_bypass_sources_after_read(self):
        self.calls.side_effect = [
            read("1"),
            AIMessage(content='{"chat":"我是 VideoMind。"}'),
            reply(""),
        ]
        self.assertIn("证据不足", self.agent.ask("视频里介绍了什么？"))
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
        with patch("videomind.context.session.search", return_value=SearchResult(hits=[], status="ok", ranks={})):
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

    def test_locate_search_results_stay_ordered_and_bounded(self):
        rows = [(uuid4(), "ASR", i * 1000, i * 1000 + 900, str(i)) for i in range(200)]
        self.records.return_value = rows
        search = next(t for t in self.agent.tools if t.name == "search_video")
        with patch("videomind.context.session.search", return_value=SearchResult(hits=[rows[90], rows[12]], status="ok", ranks={})):
            result = search.invoke({"query": "主题", "locate": True})
        self.assertIn("仅展示检索命中", result)
        times = [c.start for c in self.ctx.seen.values()]
        self.assertEqual(times, sorted(times))
        self.assertIn(90, times)
        self.assertIn(12, times)
        self.assertLessEqual(len(times), 14)

    def test_resume_rejected_summary_stops_without_fallback(self):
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
        ]
        memory = Mock()
        memory.build.return_value = ([], "")
        with patch("videomind.core.tools.reviewed_summary", side_effect=SummaryValidationError()), \
                self.assertRaisesRegex(ValueError, "未获取可核验"):
            generate_answer(self.agent, "按顺序整理算法步骤", memory)
        self.assertEqual(self.model.invoke.call_count, 1)
        self.assertFalse(self.agent.evidence)
        self.assertFalse(self.ctx.summaries)

    def test_denied_vision_stops_later_frames_but_keeps_text(self):
        import os

        import httpx
        from openai import PermissionDeniedError
        from videomind.core.executor import ToolExecutor

        self.ctx.vision = True
        self.ctx.seen["S0001"] = Cue("S0001",0,1,"文字")
        exc = PermissionDeniedError("no", response=httpx.Response(
            403, request=httpx.Request("POST","https://example.org")), body={"message":"denied"})
        executor = ToolExecutor(self.ctx, self.agent.tools, [], None)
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
        executor = ToolExecutor(self.ctx, agent.tools, [], None)
        calls = [{"name":"get_video_content","id":str(n),"args":args} for n,args in enumerate([
            {}, {"video_id":"1","start_ms":0}, {"video_id":str(self.rows[0].id)}])]
        messages = []
        executor.execute(calls, messages)
        self.records.assert_called_once()
        self.assertEqual([m.tool_call_id for m in messages], ["0","1","2"])

    def test_recommendation_requires_real_title(self):
        self.calls.return_value = AIMessage(content='{"recommend":"1","topic":"模型自行概括"}')
        self.assertIn("《连接池》", self.agent.ask("想学连接池，推荐哪一个？"))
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

    def test_period_words_do_not_require_equal_segments(self):
        row = self.rows[0]
        self.ctx.record(row, "S1", "SUBTITLE", 25000, 26000)
        self.ctx.seen["S1"] = Cue("S1",25,26,"重点在结尾")
        self.ctx.visible = {"S1"}
        answer, refs = check_answer(self.model, "开头中间结尾哪个是重点？",
            {"answer":"重点在结尾","sources":[{"id":"S1"}]}, self.ctx)
        self.assertEqual(answer, "重点在结尾")
        self.assertEqual(refs[0]["start_ms"], 25000)

    def test_channel_inventory_does_not_claim_silence_from_sparse_asr(self):
        self.records.return_value = [
            (uuid4(),"ASR",0,500,"The."),
            (uuid4(),"FRAME_DESCRIPTION",2000,2001,"有人在工作"),
            (uuid4(),"OCR",2000,2001,"标签"),
        ]
        answer = self.followup("片中是否有人口头讲解？请把环境声、字幕和口述分开说明。",
                               {"mode":"fact","query":"口述","inventory":True},
                               AIMessage(content="无法据此确认环境声或持续口述，索引中没有独立字幕。"))
        self.assertIn("无法据此确认",answer)
        self.assertIn("环境声",answer)
        self.assertIn("独立字幕",answer)
        prompt = self.model.invoke.call_args.args[0][0].content
        self.assertIn('"asr_ms": 500', prompt)
        self.assertIn("无 ASR 不代表无声", prompt)
        self.calls.assert_not_called()
        self.assertEqual({r["type"] for r in self.agent.evidence}, {"ASR","OCR","FRAME_DESCRIPTION"})

    def test_protocol_error_is_not_repeated_until_step_limit(self):
        bad = AIMessage(content="",invalid_tool_calls=[{"name":"bad","args":"{","id":"bad","error":"invalid"}])
        self.calls.return_value = bad
        result = self.agent.ask("核实视频")
        self.assertEqual(self.calls.call_count,2)
        self.assertFalse(self.agent.evidence)
        self.assertNotIn("invalid",result)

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
        draft = {"answer":"桌子","sources":[{"id":"F1"}]}
        with self.assertRaises(ValueError):
            check_answer(self.model, "看到了什么？", draft, self.ctx, mode="visual")
        self.ctx.visible = {"F1"}
        answer, evidence = check_answer(self.model, "看到了什么？", draft, self.ctx, mode="visual")
        self.assertEqual(answer, "桌子")
        self.assertEqual(evidence[0]["start_ms"], 5000)
        self.model.invoke.assert_not_called()

    def test_single_frame_without_neighbors_remains_a_single_request(self):
        import os

        self.ctx.question = "请分别列出所有文字"
        self.ctx.vision = True
        with patch.dict(os.environ, DASHSCOPE_VISION_ENABLED="true"):
            self.assertEqual(self.ctx.prepare_frames(self.rows[0], [3]), [3])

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
            return_value=SearchResult(hits=ranked, status="ok", ranks={}),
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
                    "args": {"action": "duration", "video_id": "1"},
                }
            ],
        )
        answer = self.agent.ask("第一个视频有多长？")
        self.assertEqual(answer.count("00:00:30"), 1)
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

        self.rows[1] = replace(self.rows[1], status="PROCESSING")
        result = self.followup("目前一共解析了哪些视频了", {"mode":"video_list"})
        self.assertIn("已解析完成 1 个", result)
        self.assertIn("解析中", result)
        self.assertNotIn("八个", result)
        self.records.assert_not_called()
        self.rows.clear()
        self.assertEqual(self.followup("有多少视频", {"mode":"video_list"}), "当前会话还没有视频。")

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
        self.model.invoke.assert_not_called()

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

    def test_summary_rejects_invented_quote_or_source(self):
        seen = {"S0001": Cue("S0001", 0, 1, "占比12.5%")}
        for ref in [{"id": "S9999"}, {"id": "S0001", "quote": "99%"}]:
            with self.assertRaises(ValueError):
                verify(json.dumps({"answer": "99%", "sources": [ref]}), seen)

    def test_model_requests_single_video_clarification(self):
        answer = self.followup("对比这两段视频", {"mode": "choose_video"})
        self.assertIn("一次只能分析一个视频", answer)
        self.calls.assert_not_called()
        self.records.assert_not_called()

    def test_unexpected_video_ids_cannot_silently_search_the_current_video(self):
        self.calls.return_value = AIMessage(content="", tool_calls=[{
            "id": "read", "name": "search_video", "args": {"query": "连接池", "video_ids": ["1", "2"]},
        }])
        answer = self.followup("连接池上限是多少？", {"mode": "standard"})
        self.assertIn("一次只能分析一个视频", answer)
        self.records.assert_not_called()

    def test_different_algorithms_in_one_video_can_still_be_compared(self):
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0001")]
        answer = self.followup("对比视频1中的两种方法，连接上限是多少？", {"mode":"standard"})
        self.assertIn("20", answer)
        self.assertEqual(self.ctx.touched, {self.rows[0].id})

    def test_scoped_schema_hides_target_without_mutating_tools(self):
        from videomind.core.executor import focused_schemas
        self.agent.tools = [
            t for t in self.agent.tools if t.name in {"search_video", "get_video_content", "get_frames"}
        ]
        schemas = focused_schemas(self.agent.tools)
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

    def test_scoped_read_deduplicates_only_delivered_evidence(self):
        row = self.rows[0]
        self.ctx.expand_context = True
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

    def test_valid_citations_save_a_review_call(self):
        usage = Usage(3)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("20个连接", "S0001")]
        self.assertEqual(agent.ask("几个连接"), "20个连接")
        self.assertEqual(usage.calls, 2)

    def test_budget_exhaustion_never_releases_draft(self):
        usage = Usage(2)
        agent = VideoAgent(MeteredModel(self.model, usage), self.ctx)
        self.calls.side_effect = [read("1"), reply("最多20个连接", "S0999")]
        self.assertIn("未取得可核实", agent.ask("几个连接"))
        self.assertFalse(agent.evidence)
        self.model.invoke.assert_not_called()
        self.assertEqual(usage.calls, 2)

    def test_source_replaced_during_generation(self):
        from dataclasses import replace

        def generate(messages, **kwargs):
            if self.calls.call_count == 1:
                return read("1")
            self.rows[0] = replace(self.rows[0], task_id=uuid4())
            return reply("最多20个连接", "S0001")

        self.calls.side_effect = generate
        self.assertNotIn("20个连接", self.agent.ask("几个连接"))
        self.assertFalse(self.agent.evidence)
        self.assertEqual(self.calls.call_count, 3)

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
