import unittest
from types import SimpleNamespace
from unittest.mock import patch

from videomind.core.agent import ask
from videomind.core.context import ContextBudget
from videomind.video.media import Cue
from videomind.generation.overview import batches, summarize
from videomind.rag.retrieval import Retriever
from videomind.core.runtime import MeteredModel, Usage
from tests.test_review import CUES, GOOD, scripted
from langchain_core.messages import AIMessage


def summary_model(*replies):
    return scripted(AIMessage(content="", tool_calls=[{
        "name": "summarize_video", "args": {"request": "概括视频内容"}, "id": "summary"
    }]), *replies, {"results": ["R1"]})


class OverviewTests(unittest.TestCase):
    def test_model_selects_whole_video_tool_without_keyword_match(self):
        model = summary_model(GOOD)
        index = Retriever(CUES, "keyword")
        with patch.object(index, "search", side_effect=AssertionError):
            answer = ask(model, CUES, "给这节课写一段导读", index=index)
        names = {t.name for t in model.bind_tools.call_args.args[0]}
        self.assertEqual(names, {"search_video", "get_transcript", "summarize_video", "create_demo"})
        self.assertEqual(model.invoke.call_count, 3)
        self.assertIn("60 秒", answer)
        content = model.invoke.call_args_list[1].args[0][-1].content
        self.assertIn(CUES[0].text, content)
        self.assertIn(CUES[-1].text, content)

    def test_long_video_covers_tail_then_synthesizes(self):
        cues = [Cue(f"S{i:04}", i*60, (i+1)*60, "讲解第"+str(i)+"项的原始内容。" * 100)
                for i in range(10)]
        packets = list(batches(cues))
        self.assertGreater(len(packets), 1)
        replies = [{"answer": "本段要点", "sources": [{"id": p[-1].id, "quote": p[-1].text[:15]}]}
                   for p in packets]
        replies.append({"answer": "最后一段主题", "sources": replies[-1]["sources"]})
        model = summary_model(*replies)
        memory = SimpleNamespace()
        answer = ask(model, cues, "总结一下这个视频", memory=memory, strategy="fast",
                     index=Retriever(cues, "keyword"))
        self.assertIn(packets[-1][-1].id, memory.last_evidence)
        self.assertIn("最后一段主题", answer)
        self.assertNotIn(packets[-1][-1].id, answer)
        self.assertEqual(model.invoke.call_count, len(packets)+3)
        self.assertEqual("".join(c.text for p in packets for c in p), "".join(c.text for c in cues))

    def test_not_enough_budget_fails_before_model(self):
        model = scripted(GOOD)
        cues = [Cue(f"S{i}", i, i+1, "很多资料"*700) for i in range(10)]
        with self.assertRaisesRegex(ValueError, "至少需要"):
            summarize(MeteredModel(model, Usage(limit=1), ContextBudget(16000)), cues, "总结这个视频")
        model.invoke.assert_not_called()

    def test_hallucinated_citation_rejected(self):
        model = scripted({"answer": "猜测", "sources": [{"id": "S999", "quote": "不存在"}]})
        with self.assertRaisesRegex(ValueError, "引用校验失败"):
            summarize(model, CUES, "视频讲了什么")

    def test_original_quotes_filled_from_selected_ids(self):
        model = summary_model({"claims": [{"answer": "缓存 60 秒", "sources": [{"id": "S0002"}]}]})
        memory = SimpleNamespace()
        answer = ask(model, CUES, "视频讲了什么", memory=memory)
        self.assertIn(CUES[1].text, memory.last_evidence)
        self.assertNotIn(CUES[1].text, answer)

    def test_simplified_prose_original_evidence(self):
        cues = [Cue("S0001", 0, 5, "鎖的時間為 2 分鐘"),
                Cue("S0002", 90, 105, "緩存時間為 1 小時")]
        claims = [{"subject": "鎖", "answer": "鎖的時間為 2 分鐘。", "sources": [{"id": "S0001"}]},
                  {"subject": "缓存", "answer": "缓存时间为 1 小时。", "sources": [{"id": "S0002"}]}]
        model = summary_model({"claims": claims})
        memory = SimpleNamespace()
        result = ask(model, cues, "概括视频内容", memory=memory, link=lambda t: f"https://test.example/{t}")
        self.assertIn("锁的时间为 2 分钟。缓存时间为 1 小时。", result)
        self.assertIn("00:01:30", result)
        self.assertNotIn("https:", result)
        self.assertIn("https://test.example/90", memory.last_evidence)
        self.assertIn("緩存時間為 1 小時", memory.last_evidence)
        self.assertIn("锁的时间为 2 分钟", model.invoke.call_args_list[1].args[0][-1].content)

    def test_output_budget_and_hidden_invalid_reference(self):
        cues = [Cue(f"S{i}", i*30, i*30+5, f"原文{i}") for i in range(10)]
        claims = [{"answer": "這是測試。" * 18, "sources": [{"id": c.id}]} for c in cues]
        result = summarize(scripted({"claims": claims}), cues, "概括视频内容").brief
        self.assertLessEqual(len(result.splitlines()[0]), 250)
        self.assertLessEqual(result.count(":"), 6)
        self.assertNotIn("原文", result)
        claims[-1]["sources"][0]["id"] = "S991"
        with self.assertRaisesRegex(ValueError, "引用未知证据"):
            summarize(scripted({"claims": claims}), cues, "概括视频内容")
