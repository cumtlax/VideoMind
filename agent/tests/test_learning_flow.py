"""统一生成、自动修复和沙箱边界。"""
import json
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.core.agent import VideoAgent
from videomind.core.tools import build_tools
from videomind.learning.animation import generate_trace, safe_scene
from videomind.learning.state import execution_state
from videomind.storage.models import SessionVideo
from videomind.video.media import Cue


def reply(data):
    return AIMessage(content=json.dumps(data, ensure_ascii=False))


EXAMPLE = "head = [3,2,0,-4], pos = 1"
PLAN = dict(name="遍历", code="def count(items):\n    return len(items)", layout="array", program="""(a,emit)=>{
    const values=a.head||a;
    emit(1,'开始',{values, variables:{n:values.length}});
    emit(2,'完成',{values, event:'done', highlight:[0]});
    return values.length
}""")
OK = reply({"ok": True})
ARGS = dict(title="环形链表 II", approach="快慢指针相遇后重置一个指针，同速找到入口", origin="video", input_quote=EXAMPLE, source_ids=["S0001"])


class AnimationTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.row = SessionVideo(uuid4(), "环形链表", 9000, uuid4(), "READY", "READY", None, "LOCAL", True)
        ctx = self.ctx = ToolContext(uuid4(), self.row.id, model=self.model)
        ctx.learning = True
        ctx.question = "用视频里的例子做一个动态演示"
        ctx.videos = lambda: [self.row]
        ctx.record(self.row, "S0001", "SUBTITLE", 0, 9000)
        ctx.seen["S0001"] = Cue("S0001", 0, 9, EXAMPLE)
        ctx.visible = {"S0001"}
        self.tool = next(t for t in build_tools(ctx) if t.name == "create_visualization")

    def test_video_cycle_and_note_use_one_tool_and_one_source(self):
        self.model.invoke.side_effect = [reply(PLAN), OK]
        calls = self.model.bind_tools.return_value.invoke
        calls.side_effect = [
            AIMessage(content="", tool_calls=[{"id": "a", "name": "create_visualization", "args": ARGS}]),
            AIMessage(content="", tool_calls=[{"id": "b", "name": "create_notes", "args": {"content": "快慢指针"}}]),
            AIMessage(content="演示和笔记已生成"),
        ]
        agent = VideoAgent(self.model, self.ctx)
        from videomind.core.planner import TurnPlan
        with patch("videomind.core.agent.plan_turn", return_value=TurnPlan(artifacts=("visualization","note"))):
            agent.ask(self.ctx.question + "，并整理笔记", memory=Mock(build=Mock(return_value=([], ""))))
        demo, note = self.ctx.learning_drafts
        self.assertEqual(note["references"][0]["visualization_id"], demo["id"])
        self.assertEqual(agent.evidence[0]["task_id"], str(self.row.task_id))
        trace = demo["trace"]
        self.assertEqual(trace["result"], 4)
        self.assertEqual(execution_state(trace, 1)["line_number"], 2)
        self.assertTrue(json.loads(self.tool.invoke(ARGS))["duplicate"])
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_invisible_sources_leave_a_useful_failure_when_turn_ends(self):
        calls = self.model.bind_tools.return_value.invoke
        args = ARGS | {"source_ids": [f"S{i:04}" for i in range(34)]}
        calls.return_value = AIMessage(content="", tool_calls=[
            {"name": "create_visualization", "args": args, "id": "over-limit"}])
        from videomind.core.planner import TurnPlan
        with patch("videomind.core.agent.plan_turn", return_value=TurnPlan(artifacts=("visualization",))):
            answer = VideoAgent(self.model, self.ctx, max_steps=1).ask(self.ctx.question, memory=Mock(build=Mock(return_value=([], ""))))
        self.assertIn("可见证据", answer)
        self.assertFalse(self.ctx.learning_drafts)
        self.model.invoke.assert_not_called()

    def test_input_isolated_from_question_and_transcript(self):
        self.ctx.seen["S0001"] = Cue("S0001", 0, 9, "无关转写 " + EXAMPLE)
        self.model.invoke.side_effect = [reply(PLAN), OK]
        self.tool.invoke(ARGS)
        prompt = json.loads(self.model.invoke.call_args_list[0].args[0][1].content)
        self.assertEqual(prompt, dict(problem=ARGS["title"], approach=ARGS["approach"],
                                      input={"head": [3, 2, 0, -4], "pos": 1}))

    def test_probe_catches_wrong_result_and_review_sees_displayed_code(self):
        candidate = PLAN | {"probes": [{"input": [0], "result": 1}]}
        bad = candidate | {"program": PLAN["program"].replace("return values.length", "return 4")}
        self.model.invoke.side_effect = [reply(bad), reply(candidate), OK]
        self.tool.invoke(ARGS)
        repair, review = [json.loads(c.args[0][1].content) for c in self.model.invoke.call_args_list[1:]]
        self.assertIn("期望 1", repair["error"])
        self.assertEqual(review["frames"][1]["code_line"], "return len(items)")

    def test_other_methods_must_pass_the_shared_probe(self):
        candidate = PLAN | {"probes": [{"input": [], "result": 0}]}
        bad = PLAN | {"program": PLAN["program"].replace("return values.length", "return 4")}
        self.model.invoke.side_effect = [reply(candidate), OK, reply(bad), reply(PLAN), OK]
        self.tool.invoke(ARGS | {"alternatives": [{"approach": "替代方法"}]})
        repair = json.loads(self.model.invoke.call_args_list[3].args[0][1].content)
        self.assertEqual(repair["shared_probes"], candidate["probes"])
        self.assertIn("期望 0", repair["error"])
        self.assertEqual(len(self.ctx.learning_drafts[0]["trace"]["alternatives"]), 1)

    def test_review_repair_and_rejection(self):
        reject = reply({"ok": False, "reason": "计算错误"})
        self.model.invoke.side_effect = [reply(PLAN), reject, reply(PLAN), reject]
        with self.assertRaisesRegex(ValueError, "未发布"):
            self.tool.invoke(ARGS)
        self.assertFalse(self.ctx.learning_drafts)
        self.assertIn("计算错误", self.model.invoke.call_args_list[2].args[0][1].content)

    def test_transition_can_omit_highlight_without_inventing_a_line(self):
        program = """(a,emit)=>{
            emit(null,'准备',{event:'init',values:a});
            emit('count','统计',{values:a});
            emit('done','总结',{event:'done',values:a});
            return a.length
        }"""
        self.model.invoke.side_effect = [reply(PLAN | dict(program=program, code={"entry":"def count(a):", "count":"    return len(a)"})), OK]
        trace = generate_trace(self.model,"示例",{"example":"[1,2]"},approach="计数")
        self.assertEqual([f["line_id"] for f in trace["frames"]], [None, "2", None])
        from videomind.learning.animation import rerun
        recipe = trace["spec"]["programs"][0]
        again = rerun("示例", {"example":"[1]"}, [recipe | {"program":program.replace("'count'", "null")}])
        self.assertIsNone(execution_state(again, 1)["code_line"])
        self.assertEqual(again["result"], 1)

    def test_catalog_order_and_one_problem_per_generation(self):
        from videomind.learning.animation import discover_problems
        rows = [(None, "ASR", 100, 200, "环形链表"), (None, "ASR", 400, 500, "反转链表")]
        topics = [dict(title="反转链表", methods=["迭代", "递归"], line=1),
                  dict(title="环形链表 II", methods=["快慢指针"], line=0)]
        self.model.invoke.side_effect = [reply({"items": topics}), reply(PLAN), OK]
        self.ctx.problem = discover_problems(self.model, self.ctx.question, rows)
        self.tool.invoke(ARGS | {"title": "找环入口"})
        draft, = self.ctx.learning_drafts
        group = draft["trace"]["spec"]["problems"]
        self.assertEqual(group["group"], draft["id"])
        self.assertEqual(group["index"], 0)
        self.assertEqual(group["items"][1]["methods"], ["迭代", "递归"])
        self.assertEqual(draft["title"], "环形链表 II")
        self.assertEqual(self.model.invoke.call_count, 3)
        self.model.invoke.side_effect = [reply({"items": topics[:1]}), reply({"items": []})]
        single = discover_problems(self.model, "用视频案例演示", rows)
        self.assertEqual(single["items"][0]["methods"], ["迭代", "递归"])
        self.assertIsNone(discover_problems(self.model, "只演示递归", rows))

    def test_stages_follow_code_after_rerun_and_omit_ambiguous_lines(self):
        from videomind.learning.animation import rerun, _stages
        stages = [dict(title="准备", detail="读取输入", lines=[1]), dict(title="统计", detail="返回长度", lines=[2])]
        self.model.invoke.side_effect = [reply(PLAN), reply(dict(ok=True, summary="按长度计数", stages=stages))]
        self.tool.invoke(ARGS)
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(trace["spec"]["stages"], stages)
        again = rerun("统计", {"example":"[1,2]"}, trace["spec"]["programs"])
        self.assertEqual(again["spec"]["stages"], stages)
        invalid = [None, {}, stages[0], stages[1] | {"lines":[1, 2, 300, None]}]
        self.assertEqual(_stages(invalid, ["a", "b"]), [stages[1]])

    def test_bad_anchor_drops_highlight_without_regeneration(self):
        candidate = PLAN | {"program": PLAN["program"].replace("emit(1,", "emit('missing',")}
        self.model.invoke.side_effect = [reply(candidate), OK]
        self.tool.invoke(ARGS)
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual([f["line_id"] for f in trace["frames"]], [None, "2"])
        self.assertEqual(self.model.invoke.call_count, 2)
        review = json.loads(self.model.invoke.call_args_list[1].args[0][1].content)
        self.assertIsNone(review["frames"][0]["code_line"])
        self.assertEqual(review["frames"][1]["code_line"], "return len(items)")

    def test_chat_reference_uses_only_original_lines_and_survives_rerun(self):
        from videomind.learning.animation import rerun
        from videomind.core.planner import TurnPlan
        from langchain_core.messages import HumanMessage

        code = "def count(items):\n    return len(items)  "
        history = [HumanMessage(content="历史轮次 1 用户提问 " + code, id="vm-q-0"),
                   AIMessage(content="示例\n~~~python\n" + code + "\n~~~", id="vm-a-0"),
                   HumanMessage(content="摘要", id="vm-summary")]
        self.model.invoke.side_effect = [reply(PLAN), OK] * 3
        for ref, label in [("C0:2-3", "用户代码"), ("C2:3-4", "历史对话代码"), ("C3:1-2", "历史对话代码")]:
            calls = self.model.bind_tools.return_value.invoke
            calls.side_effect = [AIMessage(content="", tool_calls=[dict(id="demo", name="create_visualization",
                args=ARGS | {"code_id":ref})]), AIMessage(content="已生成")]
            with patch("videomind.core.agent.plan_turn", return_value=TurnPlan(artifacts=("visualization",), original_code=True)), \
                    patch("videomind.video.vision.code_snapshot") as snapshot:
                VideoAgent(self.model, self.ctx).ask("用这段模拟\n"+code, memory=Mock(build=Mock(return_value=(history, ""))))
                snapshot.assert_not_called()
            self.assertNotIn("C1", self.ctx.code_messages)
            trace = self.ctx.learning_drafts[0]["trace"]
            self.assertEqual(trace["code"]["text"], code)
            self.assertEqual(trace["code"]["ref"], label)
            system, payload = self.model.invoke.call_args_list[-2].args[0]
            self.assertNotIn('emit("check"', system.content)
            self.assertEqual(json.loads(payload.content)["reference"]["numbered"],
                             "1: def count(items):\n2:     return len(items)  ")
            self.assertEqual(trace["code"], rerun("例", {"example":"[2]"}, trace["spec"]["programs"])["code"])

    def test_same_request_can_retry_after_evidence_arrives(self):
        from videomind.core.executor import ToolExecutor
        executor = ToolExecutor(self.ctx, [self.tool], [], None)
        self.ctx.visible.clear()
        self.model.invoke.side_effect = [reply(PLAN), OK]
        turns = []
        for n in range(2):
            executor.execute([dict(id=str(n), name="create_visualization", args=ARGS)], turns)
            self.ctx.visible.add("S0001")
        self.assertIn("可见证据", turns[0].content)
        self.assertEqual(json.loads(turns[1].content)["status"], "created")

    def test_repeated_calls_reuse_failure_and_accept_corrected_source(self):
        from videomind.core.executor import ToolExecutor
        executor = ToolExecutor(self.ctx, [self.tool], [], None)
        self.ctx.code_messages = {"C0": ["def count(items):", "    return len(items)"]}
        self.model.invoke.side_effect = [reply(PLAN), OK]
        turns = []
        for n, extra in enumerate([{}, {"requirements":"", "alternatives":[], "source_ids":["S0001","S0001"]},
                                   {"code_id":"C0:1-2"}]):
            executor.execute([dict(id=str(n), name="create_visualization",
                args=ARGS | {"code_id":"C9:1-2"} | extra)], turns)
        self.assertIn("对话代码", turns[0].content)
        self.assertIn("上次未生成", turns[1].content)
        self.assertEqual(json.loads(turns[2].content)["status"], "created")
        self.assertEqual(len(executor.executed), 2)

    def test_teaching_code_ignores_ocr_and_replays_named_steps(self):
        from videomind.learning.animation import rerun
        self.ctx.vision = True
        self.ctx.record(self.row, "S2", "OCR", 3000, 3000)
        self.ctx.visible.add("S2")
        self.ctx.seen["S2"] = Cue("S2", 3, 3, "```python\nwrong()\nreturn 0\n```")
        program = PLAN["program"].replace("emit(1,", "emit('init',").replace("emit(2,", "emit('finish',")
        self.model.invoke.side_effect = [reply(PLAN | dict(code={"init":"def count(a):", "gap":"", "finish":"    return len(a)"},
                                                           program=program)), OK]
        with patch("videomind.video.vision.code_snapshot") as snapshot:
            self.tool.invoke(ARGS | dict(source_ids=["S0001","S2"], code_id="S2", requirements="使用 Python"))
            snapshot.assert_not_called()
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(trace["code"]["ref"], "AI 生成")
        self.assertNotIn("wrong", trace["code"]["text"])
        self.assertNotIn("reference", json.loads(self.model.invoke.call_args_list[0].args[0][1].content))
        again = rerun("测试", {"example":"[1,2,3]"}, trace["spec"]["programs"])
        self.assertEqual([f["line_id"] for f in again["frames"]], ["1","3"])
        self.assertEqual(trace["code"]["text"], "def count(a):\n\n    return len(a)")

    def test_python_fragment_is_repaired_without_execution(self):
        self.model.invoke.side_effect = [
            reply(PLAN | {"code": "return len(items)"}),
            reply(PLAN | {"code": PLAN["code"] + "\nraise AssertionError()"}), OK]
        trace = generate_trace(self.model, "示例", {"example":"[1,2]"}, approach="计数")
        self.assertIn("Python 第1行", self.model.invoke.call_args_list[1].args[0][1].content)
        self.assertEqual(trace["result"], 2)

    def test_binary_tree_accepts_named_input_and_extra_fields(self):
        from videomind.learning.sandbox import execute
        result, = execute(["x=>[binaryTree(x).root.right.val,x.p,x.q]"], dict(root=[2,None,4], p=2, q=4))
        self.assertEqual(result["result"], [4,2,4])

    def test_multiple_methods_code_source_and_rerun(self):
        from videomind.learning.animation import rerun
        from videomind.learning.state import read_state
        self.ctx.record(self.row, "S2", "OCR", 3000, 3000)
        self.ctx.visible.add("S2")
        self.ctx.seen["S2"] = Cue("S2",3,3,"```python\n1 x = input\n2 return len(x)\n```")
        self.model.invoke.side_effect = [reply(PLAN), OK, reply(PLAN | {"name":"另一种"}), OK]
        self.ctx.question += "，使用视频原代码"
        self.ctx.original_code = True
        self.tool.invoke(ARGS | {"code_id":"S2","alternatives":[{"approach":"另一种","code_id":"S2"}]})
        d = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(d["code"]["text"], "x = input\nreturn len(x)")
        self.assertEqual(d["code"]["start_ms"], 3000)
        self.assertEqual(d["alternatives"][0]["code"]["ref"], "原片 OCR · 未复核")
        self.ctx.visualization_context = {"method":1}
        self.assertEqual(json.loads(read_state(self.ctx, 1))["method"], "另一种")
        updated = rerun("demo", {"example":"[1,2,3]"},d["spec"]["programs"])
        self.assertEqual([updated["result"],updated["alternatives"][0]["result"]],[3,3])
        self.assertEqual(self.model.invoke.call_count,4)

    def test_free_svg_and_rejected_script(self):
        svg = PLAN | {"layout":"free","program":"""(a,emit)=>{
         for(let i=1;i<=2;i++) emit(i,'图',{svg:"<svg viewBox='0 0 100 90'><text>"+i+"</text></svg>"})
         return 2}"""}
        self.model.invoke.side_effect = [reply(svg),OK]
        d = generate_trace(self.model,"测试",{"example":"1"},approach="测试")
        self.assertIn("<text>2</text>",d["frames"][1]["svg"])
        self.model.invoke.side_effect = [reply(svg | {"program":svg["program"].replace("text","script")})]*2
        with self.assertRaises(ValueError):
            generate_trace(self.model,"测试",{"example":"1"},approach="测试")

    def test_verified_frame_wins_over_diverging_ocr(self):
        from videomind.learning.animation import _reference

        self.ctx.vision = True
        screen = "```python\nitems = data\nreturn len(items)\n```"
        self.ctx.seen["S2"] = Cue("S2", 3, 3, screen)
        sources = {"S2": {"source_type": "OCR", "start_ms": 3000}}
        with patch("videomind.storage.repositories.VideoRepository.get"), patch(
            "videomind.video.vision.code_snapshot", return_value=screen
        ):
            exact = _reference(self.ctx, self.row, sources, "S2")
            self.assertEqual(exact["ref"], "视频原代码")
            self.ctx.seen["S2"] = Cue("S2", 3, 3, screen.replace("len", "Ln"))
            corrected = _reference(self.ctx, self.row, sources, "S2")
            self.assertIn("AI 整理", corrected["ref"])
            self.assertEqual(corrected["code"], exact["code"])
            self.assertEqual(corrected["ms"], 3000)

    def test_partial_original_code_keeps_only_verified_method(self):
        self.ctx.original_code = True
        self.ctx.record(self.row, "F2", "OCR", 3000, 3000)
        self.ctx.visible.add("F2")
        self.ctx.seen["F2"] = Cue("F2",3,3,"```python\nx = input\nreturn len(x)\n```")
        self.model.invoke.side_effect = [reply(PLAN), OK]
        self.tool.invoke(ARGS | {"alternatives":[{"approach":"另一种", "code_id":"F2"}]})
        draft, = self.ctx.learning_drafts
        self.assertEqual(draft["omitted_methods"], 1)
        self.assertEqual(draft["trace"]["code"]["start_ms"], 3000)
        self.assertEqual(draft["trace"]["spec"]["approach"], "另一种")

    def test_conflict_requires_independent_result_not_majority(self):
        bad = PLAN | {"program":PLAN["program"].replace("return values.length", "return 42")}
        self.model.invoke.side_effect = [reply(bad), OK, reply(bad), OK, reply(PLAN), OK, reply({"result":4})]
        self.tool.invoke(ARGS | {"alternatives":[{"approach":"二"},{"approach":"三"}]})
        draft, = self.ctx.learning_drafts
        self.assertEqual(draft["omitted_methods"], 2)
        self.assertEqual(draft["trace"]["result"], 4)
        self.assertNotIn("42", self.model.invoke.call_args.args[0][1].content)

    def test_conflict_without_verified_result_rejects_all(self):
        bad = PLAN | {"program":PLAN["program"].replace("return values.length", "return 42")}
        self.model.invoke.side_effect = [reply(bad), OK, reply(PLAN), OK, reply({})]
        with self.assertRaisesRegex(ValueError, "结果不一致"):
            self.tool.invoke(ARGS | {"alternatives":[{"approach":"二"}]})
        self.assertFalse(self.ctx.learning_drafts)

    def test_missing_catalog_method_remains_available(self):
        self.ctx.problem = dict(index=0, items=[dict(title=ARGS["title"], methods=["甲", "乙"])])
        self.model.invoke.side_effect = [reply(PLAN), OK]
        self.tool.invoke(ARGS | {"method_name": "乙"})
        self.tool.invoke(ARGS)
        draft, = self.ctx.learning_drafts
        self.assertEqual(draft["trace"]["spec"]["pending_methods"], ["甲"])
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_invisible_alternative_does_not_invalidate_primary(self):
        self.model.invoke.side_effect = [reply(PLAN), OK]
        self.tool.invoke(ARGS | {"alternatives":[{"approach":"另一种","source_ids":["unknown"]}]})
        draft, = self.ctx.learning_drafts
        self.assertEqual(draft["trace"]["spec"]["pending_methods"], ["另一种"])
        self.assertEqual(len(draft["source_refs"]), 1)
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_missing_input_on_first_method_does_not_block_second(self):
        self.model.invoke.side_effect = [reply({"missing_input":True}), reply(PLAN), OK]
        self.tool.invoke(ARGS | {"method_name":"甲", "alternatives":[{"approach":"另一种", "method_name":"乙"}]})
        spec = self.ctx.learning_drafts[0]["trace"]["spec"]
        self.assertEqual(spec["pending_methods"], ["甲"])
        self.assertEqual(spec["approach"], "另一种")

    def test_alternative_failure_preserves_primary(self):
        self.model.invoke.side_effect = [reply(PLAN), OK, reply({}), reply({})]
        self.tool.invoke(ARGS | {"alternatives":[{"approach":"补充"}]})
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(trace["result"], 4)
        self.assertEqual(trace["alternatives"], [])
        self.assertEqual(len(trace["spec"]["programs"]), 1)
        agent = VideoAgent(self.model, self.ctx)
        agent.plan = Mock(artifacts=("visualization",))
        answer = agent._finish_learning("三种方法均已生成")
        self.assertNotIn("均已生成", answer)
        self.assertIn("1 种解法未通过", answer)

    def test_matrix_ocr_preserves_grid_shape_and_source(self):
        example = "matrix = [[1, -3], [0, 4]]"
        self.ctx.record(self.row, "S0001", "OCR", 0, 9000)
        self.ctx.seen["S0001"] = Cue("S0001", 0, 9, example)
        grid = PLAN | {"layout": "grid", "columns": 2, "code": "def count(matrix):\n    return len(matrix)",
                       "program": "(a,e)=>{const values=a.flat();e(1,'矩阵',{values});"
                                  "e(2,'结果',{values,highlight:[3]});return a.length}"}
        self.model.invoke.side_effect = [reply(grid), OK]
        self.tool.invoke(ARGS | {"title": "矩阵", "approach": "读取矩阵行数", "input_quote": example})
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(trace["spec"]["columns"], 2)
        self.assertEqual(trace["frames"][0]["values"], [1, -3, 0, 4])

    def test_spoken_number_sequences_and_typed_strings(self):
        from videomind.learning.sandbox import input_value
        for example in ("0 1 0 3 12", "0、1、0、3、12", "0，1，0，3，12", "[0、1、0、3、12]",
                        "nums = [0 1 0 3 12]", "0, 1, 0, 3, 12"):
            with self.subTest(example=example):
                self.assertEqual(input_value(example), [0, 1, 0, 3, 12])
        self.assertEqual(input_value("【−3、-2、1.5】"), [-3, -2, 1.5])
        self.assertEqual(input_value('"0 1 0"'), "0 1 0")
        self.assertEqual(input_value(json.dumps(list(range(512)))), list(range(512)))
        with self.assertRaises(ValueError):
            input_value("x" * 4097)
        self.assertEqual(input_value("001 01"), "001 01")
        self.assertEqual(input_value("a 1 2"), "a 1 2")
        self.assertEqual(input_value('["0","1"]'), ["0", "1"])

    def test_spoken_input_and_partial_methods(self):
        self.ctx.seen["S0001"] = Cue("S0001", 0, 9, "输入0、1、0、3、12，输出1、3、12、0、0。")
        self.model.invoke.side_effect = [OK, reply({}), reply({}), reply(PLAN), OK]
        self.tool.invoke(ARGS | {"input_quote": "0 1 0 3 12", "alternatives": [{"approach": "遍历"}]})
        trace = self.ctx.learning_drafts[0]["trace"]
        self.assertEqual(trace["frames"][0]["values"], [0, 1, 0, 3, 12])
        self.assertEqual(trace["spec"]["approach"], "遍历")
        self.assertEqual(len(trace["spec"]["programs"]), 1)

    def test_error_stage_without_guest_text(self):
        self.model.invoke.side_effect = [reply(PLAN | {"program": "()=>{throw Error('private input must be an array')}"})]*2
        with self.assertRaisesRegex(ValueError, "沙箱运行.*输入应为数组") as caught:
            self.tool.invoke(ARGS)
        self.assertNotIn("private", str(caught.exception))
        self.assertFalse(self.ctx.learning_drafts)

    def test_input_protocol_and_invalid_program(self):
        from videomind.learning.sandbox import input_value
        self.assertEqual(input_value("nums=[1, 2], target=2"), {"nums":[1,2], "target":2})
        self.assertEqual(input_value('s="holo"'), "holo")
        self.assertEqual(input_value("输入: root = [2,1,3]"), [2, 1, 3])
        self.assertEqual(input_value("输入：root = [2,1,3]\n输出: true"), [2, 1, 3])
        self.assertEqual(input_value("输入: [2,1,3]"), [2, 1, 3])
        with self.assertRaises(ValueError):
            input_value("输入: 输出:")
        with self.assertRaises(ValueError):
            input_value("nums=[1]; not_json")
        self.model.invoke.side_effect = [reply(PLAN | {"program":"(a,e)=>{for(;;){}}"})] * 2
        with self.assertRaisesRegex(ValueError, "未发布"):
            self.tool.invoke(ARGS)
        self.assertFalse(self.ctx.learning_drafts)

    def test_guest_limits_and_no_host(self):
        from videomind.learning.sandbox import execute
        d, = execute(["()=>[typeof fetch, typeof process, typeof document, typeof require]"], [])
        self.assertEqual(d["result"], ["undefined"]*4)
        full, = execute(["(x,emit)=>{for(let i=0;i<512;i++)emit(1,'x');return 512}"], [])
        self.assertEqual(len(full["frames"]), 512)
        for code in ["()=>{while(true){}}","()=>Array(10000000).fill(1)","(x,emit)=>{for(let i=0;i<513;i++)emit(1,'x')}"]:
            with self.assertRaises(ValueError):
                execute([code], [])

    def test_review_combines_spoken_and_visual_input(self):
        self.ctx.seen["S0001"] = Cue("S0001", 0, 5, "数组为 [2,7,3,6]")
        self.ctx.record(self.row, "S0002", "ASR", 5000, 9000)
        self.ctx.visible.add("S0002")
        self.ctx.seen["S0002"] = Cue("S0002", 5, 9, "目标值是九")
        params = dict(nums=[2,7,3,6], target=9)
        args = ARGS | dict(title="两数之和", approach="哈希表", input_quote="nums=[2,7,3,6], target=9",
                           source_ids=["S0001", "S0002"])
        conflict = reply({"ok": False, "reason": "目标值与口述不符"})
        self.model.invoke.side_effect = [conflict, OK, reply(PLAN | {"program":PLAN["program"].replace("a.head", "a.nums")}), OK]
        with self.assertRaisesRegex(ValueError, "未能核实") as caught:
            self.tool.invoke(args | {"input_quote":"nums=[2,7,3,6], target=8"})
        self.assertIn("目标值与口述不符", caught.exception.hint)
        self.tool.invoke(args)
        review = json.loads(self.model.invoke.call_args_list[1].args[0][1].content)
        self.assertEqual(review["candidate"], params)
        self.assertEqual(review["sources"], ["数组为 [2,7,3,6]", "目标值是九"])
        self.assertEqual(self.ctx.learning_drafts[0]["trace"]["result"], 4)

    def test_foreign_hidden_and_fabricated_input(self):
        self.model.invoke.return_value = reply({})
        for override in (dict(approach=" "), dict(input_quote="pos = 2"), dict(source_ids=[]), dict(origin="user"),
                         dict(source_ids=["F3"]), dict(input_quote="[2,3,0,-4]")):
            with self.assertRaises(ValueError):
                self.tool.invoke(ARGS | override)
        for field in ("video_id", "task_id", "type"):
            ref = self.ctx.refs["S0001"]
            original, ref[field] = ref[field], str(uuid4())
            with self.assertRaises(ValueError):
                self.tool.invoke(ARGS)
            ref[field] = original
        self.model.invoke.reset_mock()
        self.ctx.visible.clear()
        with self.assertRaises(ValueError):
            self.tool.invoke(ARGS)
        self.model.invoke.assert_not_called()

    def test_failed_generation_can_retry_but_success_cannot_publish_twice(self):
        self.model.invoke.side_effect = [reply({}), reply({}), reply(PLAN), OK]
        with self.assertRaises(ValueError):
            self.tool.invoke(ARGS)
        revised = ARGS | {"approach":"沿着 next 向前移动"}
        self.tool.invoke(revised)
        self.tool.invoke(revised)
        self.assertEqual(self.model.invoke.call_count, 4)
        self.assertEqual(len(self.ctx.learning_drafts), 1)

    def test_wrong_neighbor_is_rejected_without_spending_generation_budget(self):
        from videomind.core.planner import TurnInput

        self.ctx.request = TurnInput.read("用 01:37 的例子画图")
        for key, seconds, word in [("S0001", 97, "holo"), ("S0002", 100, "hole")]:
            self.ctx.record(self.row, key, "OCR", seconds * 1000, seconds * 1000 + 1)
            self.ctx.seen[key] = Cue(key, seconds, seconds, word)
            self.ctx.visible.add(key)
        with self.assertRaisesRegex(ValueError, "相邻画面"):
            self.tool.invoke(ARGS | {"input_quote": "hole", "source_ids": ["S0002"]})
        self.assertFalse(self.ctx.learning_drafts)
        self.model.invoke.assert_not_called()

    def test_single_array_keeps_order_and_repetitions_across_display_formats(self):
        from videomind.learning.animation import _check_input
        model = Mock()
        source = ["输入：[ 1, 8, 8, -2 ]"]
        model.invoke.return_value = OK
        _check_input(model, "height = [1,8,8,-2]", source)
        model.invoke.assert_called_once()
        model.invoke.return_value = reply({})
        for wrong in ("[1,8,-2]", "[1,8,-2,8]", "[1,88,-2]", "[1,8,8,2]"):
            with self.assertRaises(ValueError):
                _check_input(model, wrong, source)

    def test_normalization_preserves_numbers_and_order(self):
        from videomind.learning.animation import _supported

        self.assertTrue(_supported("[1,-2,3]", "数组【1，−2，3】"))
        for quote in ("2", "[1, 2, 3]", "[1,-2]", "[3,-2,1]", "[1,-2,3,3]"):
            self.assertFalse(_supported(quote, "数组 [1,-2,3]"))
        self.assertFalse(_supported("1", "10"))
        self.assertFalse(_supported("holo", "hole"))

    def test_missing_input_returns_to_evidence_even_at_review(self):
        missing = reply({"missing_input": True})
        for responses in ([missing], [reply(PLAN), missing]):
            self.model.invoke.side_effect = responses
            with self.assertRaisesRegex(ValueError, "缺少完整输入"):
                self.tool.invoke(ARGS)
            self.assertFalse(self.ctx.learning_drafts)

    def test_sandbox_and_limits(self):
        for attack in ("<script/>", "<iframe/>", "<a href='x'/>", "<style/>", "<meta/>",
                       "<span onclick='a'/>", "<svg viewBox='0 0 2 2'><foreignObject/></svg>",
                       "<p style='color:red'/>", "<p fill='url(x)'/>", "<img src='x'/>",
                       "<span data-steps='6'/>", "<span transform='url(x)'/>", "<!--unsafe-->", "<p>" * 14 + "</p>" * 14):
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                safe_scene(f"<svg viewBox='0 0 2 2'>{attack}<text>内容</text></svg>")
        self.assertIn("复用画面", safe_scene("<svg viewBox='0 0 2 2'><text>复用画面</text></svg>"))
        with self.assertRaisesRegex(ValueError, "无可见元素"):
            safe_scene("<svg viewBox='0 0 2 2'><g/></svg>")
