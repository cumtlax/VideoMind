from contextlib import redirect_stdout
from io import StringIO
import sys
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import numpy as np

from videomind.core.agent import ask
from videomind.core.decision import video_task
from videomind.cli import main
from videomind.evaluate import evaluate
from videomind.video.media import Cue
from videomind.rag.retrieval import Retriever
from videomind.rag.chunking import chunks
from videomind.rag.rewrite import rewrite
from videomind.core.runtime import MeteredModel, Usage
from tests.test_evidence import request
from tests.test_review import CUES, GOOD, ROOT, scripted


def rows(*texts):
    return [Cue(f"S{i:04}", 2*i, 2*i+2, text) for i, text in enumerate(texts, 1)]


class RagTests(unittest.TestCase):
    def test_traditional_script_search_preserves_verbatim_citation(self):
        cues = rows("緩存穿透的處理方法", "空值緩存 60 秒")
        index = Retriever(cues, "keyword")
        self.assertEqual(index.search("缓存穿透")[0], cues[0])
        self.assertEqual(index.search("緩存穿透")[0].text, cues[0].text)

    def test_sentence_chunks_keep_all_characters_and_overlap(self):
        text = "前文" * 90 + "。" + "下一段说明" * 130
        parts = [part for part, _ in chunks(rows(text))]
        self.assertTrue(parts[0].endswith("。"))
        self.assertEqual(text, parts[0] + "".join(s[32:] for s in parts[1:]))
        self.assertTrue(all(len(s) <= 240 for s in parts))

    def test_parent_context_can_supply_missing_reason_with_own_id(self):
        cues = rows("右指针向左移动。", "因为当前的和已经太大。", "因此排除最大值。")
        index = Retriever(cues, "keyword")
        self.assertEqual(index.search("右指针"), [cues[0]])
        model = scripted(request("右指针"), {"answer":"当前的和太大",
                                          "sources":[{"id":"S0002","quote":"当前的和已经太大"}]})
        answer = ask(model, cues, "为什么？", index=index, include_evidence=True)
        self.assertIn("[S0002] 00:00:04.000", answer)
        self.assertNotIn("[S0001]", answer)
        report = evaluate(index, [{"query":"右指针", "windows":[[4, 6]]}], 1)
        self.assertEqual(report["recall@5"], 0)

    def test_cross_cue_bigram_and_pause_cutoff(self):
        cues = rows("发生死", "锁以后", "如何处理")
        cues.append(Cue("S0004", 25, 27, "其他知识点"))
        index = Retriever(cues, "keyword")
        hits = index.search("死锁")
        self.assertEqual(hits, cues[:2])
        self.assertEqual(index.expand(hits), cues[:3])
        self.assertFalse(index.search("理其"))

    def test_repeated_phrases_and_code_identifiers(self):
        cues = rows("lookup user_id", "lookup user_id", "lookup user_id column", "lookup user_ids")
        hits = Retriever(cues, "keyword").search("user_id")
        self.assertEqual(hits[0], cues[0])
        self.assertEqual(hits[1], cues[2])
        self.assertNotIn(cues[-1], hits)
        self.assertTrue(Retriever(rows("the vendors were auditing"), "keyword").search("vendor audit"))

    def test_chapter_filter_blocks_candidates_and_neighbor_leakage(self):
        cues = [Cue(f"S{i}", i*30, (i+1)*30, "接下来讲订阅" if i == 12 else "讨论数据库")
                for i in range(24)]
        index = Retriever(cues, "keyword")
        self.assertEqual(len(index.chapters), 2)
        self.assertFalse(index.search("订阅", chapter=1))
        self.assertEqual(index.search("订阅", chapter=2), [cues[12]])
        self.assertTrue(all(c.start >= 360 for c in index.expand(index.search("数据库", chapter=2))))
        with self.assertRaises(ValueError):
            index.search("数据库", chapter=3)
        with patch.object(index, "search", wraps=index.search) as lookup:
            answer = ask(scripted(request("订阅"), {"sources":[]}), cues, "第 1 章有订阅吗？", decision=video_task(chapter=1), index=index)
            lookup.assert_called_once_with("订阅", chapter=1)
            self.assertIn("不足", answer)
        read = AIMessage(content="", tool_calls=[
            {"name":"get_transcript","args":{"start":360,"end":380},"id":"transcript"}])
        model = scripted(read, {"sources":[]})
        ask(model, cues, "第 1 章有订阅吗？", decision=video_task(chapter=1), index=index)
        self.assertIn("没有匹配字幕", model.invoke.call_args.args[0][-2].content)

    def test_history_rewrite_cost_and_fallback(self):
        index = Retriever(CUES, "keyword")
        history = [HumanMessage(content="请解释空值缓存")]
        usage = Usage(4)
        raw = scripted(request("它多久"), AIMessage(content="空值缓存 时长"), GOOD)
        result = ask(MeteredModel(raw, usage), CUES, "它多久？", decision=video_task(recall="follow"), history=history, index=index)
        self.assertIn("60 秒", result)
        self.assertIn("请解释空值缓存", raw.invoke.call_args_list[1].args[0][-1].content)
        self.assertEqual(usage.calls, 3)
        self.assertTrue(any(isinstance(m, ToolMessage) for m in raw.invoke.call_args.args[0]))
        for original, invalid in [("等待 20 秒", "wait 30 seconds"), ("user_id 列", "column"),
                                  ("翻译测试", "one\ntwo")]:
            self.assertEqual(rewrite(scripted(AIMessage(content=invalid)), original), original)

    def test_weak_translation_does_not_hide_original_term(self):
        cues = rows("restore with pg_restore", "missing database")
        index = Retriever(cues, "keyword")
        self.assertEqual(index.search("unrelated translation", original="pg_restore 命令"), [cues[0]])

    def test_noisy_semantic_hit_does_not_outrank_meaningful_text(self):
        cues = rows("Um", "The product was sold out.")
        with patch("videomind.rag.retrieval.Encoder") as encoder:
            encoder.return_value.index.return_value = (np.array([[.96],[.9],[.89]]), "test")
            encoder.return_value.encode.return_value = np.array([[1.]])
            index = Retriever(cues, "hybrid")
            self.assertEqual(index.expand(index.search("product")), [cues[1]])

    def test_unrelated_terms_in_separate_passages_do_not_support_a_rewrite(self):
        cues = [Cue("S1", 0, 1, "The cake is ready."), Cue("S2", 70, 71, "A storage system.")]
        with patch("videomind.rag.retrieval.Encoder") as encoder:
            encoder.return_value.index.return_value = (np.array([[.81],[.82]]), "test")
            encoder.return_value.encode.return_value = np.array([[1.],[1.]])
            index = Retriever(cues, "hybrid")
            index.multilingual = True
            self.assertFalse(index.search("cake storage temperature safety", original="蛋糕冷藏温度"))

    def test_cli_expansion_is_local(self):
        argv = ["main.py", str(ROOT / "demo.srt"), "--retrieval", "keyword", "--search",
                "空值", "--within-chapter", "1", "--with-context"]
        with patch.object(sys, "argv", argv), patch("videomind.config.model_from_env", side_effect=AssertionError), \
                redirect_stdout(StringIO()) as out:
            main()
        self.assertIn("S0002", out.getvalue())
        self.assertIn("S0003", out.getvalue())
