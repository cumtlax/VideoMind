from contextlib import chdir, closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from videomind.core.agent import ask
from videomind.core.context import ContextBudget
from videomind.memory import Memory
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_demo import payload
from tests.test_review import CUES, GOOD, ROOT, scripted


def calls(*items):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {"request": request}, "id": f"call{i}"}
        for i, (name, request) in enumerate(items)
    ])


class AgentToolsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.index = Retriever(CUES, "keyword")

    def test_summary_and_demo_in_same_round_preserve_both_results(self):
        model = scripted(calls(("summarize_video", "概括内容"),
                               ("create_demo", "两数之和 [2,3,4,6,8] 目标值9")), GOOD, {"results": ["R1", "R2"]})
        with closing(Memory(ROOT / "demo.srt", CUES)) as memory:
            answer = ask(model, CUES, "写个导读，再做一个可操作的示例", index=self.index,
                         memory=memory)
            self.assertIn("关键时间点", answer)
            self.assertIn("S0002", memory.last_evidence)
        data = payload(Path(answer.splitlines()[-1]))
        self.assertEqual((data["kind"], data["goal"]), ("two", 9))
        self.assertEqual(model.invoke.call_count, 3)

    def test_nested_calls_share_request_budget_and_do_not_fabricate_output(self):
        raw = scripted(calls(("summarize_video", "概括内容")), {"answer": "", "sources": []})
        usage = Usage(limit=2)
        # 选择工具本身和工具内部的请求使用同一个计数器。
        cues = CUES * 800
        result = ask(MeteredModel(raw, usage, ContextBudget(16000)), cues, "写段导读",
                     index=Retriever(cues, "keyword"))
        self.assertIn("至少需要", result)
        self.assertNotIn("关键时间点", result)
        self.assertEqual(usage.calls, 2)

    def test_demo_survives_other_tool_failure(self):
        model = scripted(calls(("create_demo", "三数之和"),
                               ("summarize_video", "概括内容")),
                         {"answer": "猜测", "sources": [{"id": "missing"}]}, {"results": ["R1"]})
        result = ask(model, CUES, "生成示例并概括", index=self.index)
        path = next(Path(line) for line in result.splitlines() if line.endswith(".html"))
        self.assertTrue(path.is_file())
        self.assertIn("引用校验失败", result)
        self.assertNotIn("猜测", result)

    def test_search_can_precede_demo_and_history_reaches_planner(self):
        lookup = AIMessage(content="", tool_calls=[
            {"name": "search_video", "args": {"query": "缓存"}, "id": "lookup"}])
        model = scripted(lookup, calls(("create_demo", "这个知识点")),
                         {"kind": "two", "ids": ["S0002"]}, {"results": ["R1"]})
        history = [HumanMessage(content="我们接着讨论两数之和")]
        result = ask(model, CUES, "我想自己动手试试", history=history, index=self.index)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())
        selection_messages = model.invoke.call_args_list[1].args[0]
        self.assertTrue(any(isinstance(m, ToolMessage) for m in selection_messages))
        planning_messages = model.invoke.call_args_list[2].args[0]
        self.assertIn(history[0], planning_messages)

    def test_regular_question_cannot_reuse_previous_overview_evidence(self):
        model = scripted(AIMessage(content="", tool_calls=[
            {"name": "search_video", "args": {"query": "空值缓存"}, "id": "lookup"}]), GOOD)
        with closing(Memory(ROOT / "demo.srt", CUES)) as memory:
            memory.last_evidence = "旧概述"
            result = ask(model, CUES, "视频里有没有动态演示？", index=self.index, memory=memory)
            self.assertNotIn("旧概述", memory.last_evidence)
            self.assertIn("[S0002]", memory.answer_evidence)
            self.assertNotIn("[S0002]", result)
        self.assertIn("60 秒", result)
        self.assertFalse(Path("outputs/demos").exists())

    def test_deep_plan_can_choose_summary_tool(self):
        model = scripted({"tasks": [{"question": "概括全片", "query": "视频主题", "visual": False}]},
                         calls(("summarize_video", "概括全片")), GOOD, {"results": ["R1"]})
        with closing(Memory(ROOT / "demo.srt", CUES)) as memory:
            result = ask(model, CUES, "总结这个视频", index=self.index, strategy="deep", memory=memory)
            self.assertIn("S0002", memory.last_evidence)
        self.assertIn("关键时间点", result)

    def test_summary_can_be_intermediate_step_before_demo(self):
        model = scripted(calls(("summarize_video", "确定视频主题")), GOOD,
                         calls(("create_demo", "两数之和")), {"results": ["R2"]})
        with closing(Memory(ROOT / "demo.srt", CUES)) as memory:
            result = ask(model, CUES, "动态演示这个算法", index=self.index, memory=memory)
            self.assertEqual(memory.answer_evidence, "")
        self.assertNotIn("关键时间点", result)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())
        self.assertEqual(model.invoke.call_count, 4)

    def test_unknown_result_id_rejected_and_existing_path_preserved(self):
        model = scripted(calls(("create_demo", "二分查找")),
                         {"results": ["R999"]}, {"results": ["R1"]})
        result = ask(model, CUES, "演示二分查找", index=self.index)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())
        self.assertEqual(model.invoke.call_count, 3)

    def test_model_cannot_replace_created_path_or_expand_checked_summary(self):
        model = scripted(calls(("create_demo", "二分查找")),
                         {"results": ["R1"], "answer": "文件已上传到假的位置", "sources": []})
        result = ask(model, CUES, "演示二分查找", index=self.index)
        self.assertNotIn("假的位置", result)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())

    def test_budget_exhausted_inside_tool_still_delivers_generated_file(self):
        model = scripted(calls(("create_demo", "这个知识点")),
                         {"kind": "two", "ids": ["S0002"]})
        usage = Usage(limit=2)
        result = ask(MeteredModel(model, usage), CUES, "动态演示这个算法", index=self.index)
        self.assertIn("可能未覆盖全部要求", result)
        self.assertTrue(Path(result.splitlines()[-1]).is_file())
        self.assertEqual(usage.calls, 2)
