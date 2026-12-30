import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from videomind.context.session import ToolContext
from videomind.core.tools import build_tools
from videomind.rag.hybrid import search
from videomind.rag.rerank import fuse
from videomind.storage.database import initialize
from videomind.storage.repositories import (
    ConversationRepository,
    PartRepository,
    SegmentRepository,
    TaskRepository,
    UserRepository,
)
from videomind.workflow.index import IndexService


class TopicTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(uuid4(), "ASR", i*1000, i*1000+900, text)
                     for i, text in enumerate(["先讲普通队列。", "普通队列按到达顺序。", "空时返回负一。",
                                               "下一题。", "优先队列按优先级。", "优先队列空时返回零。"])]

    def test_spoken_negative_is_not_positive(self):
        from videomind.core.claims import check_numbers

        check_numbers("返回 -1", ["返回负1"])
        check_numbers("返回负一", ["返回 -1"])
        with self.assertRaises(ValueError):
            check_numbers("返回1", ["返回负1"])

    def test_topic_before_rerank_and_expansion(self):
        from videomind.video.boundaries import topic_window

        self.assertEqual(topic_window(self.rows, "普通队列"), self.rows[:3])
        self.assertEqual(topic_window(self.rows, "优先队列"), self.rows[3:])
        self.assertIsNone(topic_window(self.rows, "队列"))
        self.assertIsNone(topic_window(self.rows, "无关术语"))
        self.assertIsNone(topic_window(self.rows[:3], "普通队列"))

    def test_topic_filter_does_not_hide_transition_in_location_question(self):
        ctx = ToolContext(uuid4(), topic="普通队列")
        with patch("videomind.context.session.SegmentRepository.evidence", return_value=self.rows), patch(
            "videomind.context.session.search", return_value=None
        ) as search_mock:
            for locate, expected in [(False, self.rows[:3]), (True, self.rows)]:
                ctx.lookup(ctx.conversation_id, uuid4(), 0, None, "", "返回", locate=locate)
                self.assertEqual(search_mock.call_args.args[0], expected)


class RankingTests(unittest.TestCase):
    def test_rare_action_can_outweigh_repeated_subject_within_candidates(self):
        corpus = ["工人给他拿了水壶。", "工人拿扳手把螺丝拧紧。", "工人给他准备好工具。"]
        corpus.extend(f"其他话题{i}" for i in range(12))
        rows = [(uuid4(), "ASR", i * 1000, (i + 1) * 1000, text) for i, text in enumerate(corpus)]
        nearest = [(rows[1][0], .921, len(rows)), (rows[0][0], .902, len(rows))]
        with patch("videomind.rag.hybrid._semantic", return_value=nearest):
            result = search(rows, "工人给他什么东西拧紧", expand=False)
        self.assertEqual(result.ranks["BM25"][0], rows[0][0])
        self.assertEqual(result.hits[0], rows[1])
        self.assertFalse(search(rows, "工拿他拧", hybrid=False).hits)

    def test_rrf_rewards_shared_hit(self):
        self.assertEqual(fuse([1, 2], [3, 2])[0], 2)

    def test_speech_question_includes_answer_after_condition(self):
        rows = [(uuid4(), "ASR", i * 2000, i * 2000 + 1750, text)
                for i, text in enumerate(["为什么要预热？", "刚开机时，", "需要等待温度稳定。"])]
        self.assertEqual(search(rows, "为什么要预热", hybrid=False, expand=False).hits, rows[:1])
        self.assertEqual(search(rows, "为什么要预热", hybrid=False).hits, rows)

    def test_spoken_single_digits_rerank_existing_candidates_only(self):
        rows = [(uuid4(), "ASR", i * 1000, i * 1000 + 900, text)
                for i, text in enumerate(["计数规则", "计数规则是加1再减2", "完全无关"])]
        result = search(rows, "计数规则是加一再减二", hybrid=False, expand=False)
        self.assertEqual(result.hits[0], rows[1])
        self.assertNotIn(rows[-1], result.hits)

    def test_keyword_fallback_and_repeat_filter(self):
        rows = [
            (uuid4(), kind, i * 1000, i * 1000 + 900, "空值缓存")
            for i, kind in enumerate(["ASR", "ASR", "OCR", "SUMMARY"])
        ]
        with patch("videomind.rag.hybrid.query_vector", side_effect=ValueError):
            result = search(rows, "空值缓存")
        self.assertIn("降级", result.status)
        self.assertCountEqual([r[1] for r in result.hits], ["ASR", "OCR"])

    def test_neighbor_expansion(self):
        rows = [
            (uuid4(), "SUBTITLE", a, a + 1000, text)
            for a, text in [(0, "引入"), (1000, "滑动窗口"), (2000, "下一步"), (70000, "无关内容")]
        ]
        result = search(rows, "滑动窗口", hybrid=False)
        self.assertEqual(result.hits[0], rows[1])
        self.assertIn(rows[2], result.hits)
        self.assertNotIn(rows[-1], result.hits)

    def test_context_includes_followup_after_filler_without_crossing_gaps(self):
        from videomind.context.session import with_neighbors

        rows = [(uuid4(), "ASR", start, start + 1000, text) for start, text in (
            (0, "很早的内容。"), (20000, "怎么连接？"), (22000, "首先呢，"),
            (24000, "打开配置。"), (26000, "填写地址。"), (40000, "其他内容。"),
        )]
        self.assertEqual(with_neighbors([rows[1]], rows), rows[1:5])
        self.assertEqual(with_neighbors([rows[1]], rows[:3]), rows[1:3])


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class PgvectorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"],
                VIDEOMIND_SCHEMA="videomind_v24_rag_test",
            )
        )
        initialize()
        self.session = ConversationRepository().create(UserRepository().get_or_create("rag"))
        self.video, self.task, _ = TaskRepository().register(
            self.session, str(uuid4()), "LOCAL", "课程", "config"
        )
        part = PartRepository().create(self.task, self.video, 0, 0, 60000, status="READY")
        for i, (kind, text) in enumerate(
            [
                ("SUBTITLE", "空值缓存 60 秒。"),
                ("OCR", "Excel 数据透视表"),
                ("FRAME_DESCRIPTION", "一只金毛犬在海边奔跑"),
                ("ASR", "今天学习量子力学"),
            ]
        ):
            SegmentRepository().create(self.video, kind, i * 10000, i * 10000 + 1000, text, part_id=part)
        self.rows = SegmentRepository().evidence(self.session, self.task)

    def test_summary_includes_only_background_visual_samples(self):
        repo = SegmentRepository()
        part = repo.part_for_time(self.task, 30000)
        repo.create(self.video, "FRAME_DESCRIPTION", 31000, 31001, "自动采样", part_id=part,
                    is_generated=True, metadata={"sample":"no_speech"})
        self.assertEqual(len(repo.transcript(self.session,self.task)),2)
        rows = repo.transcript(self.session,self.task,include_visual=True)
        self.assertEqual([r[1] for r in rows],["SUBTITLE","ASR","FRAME_DESCRIPTION"])
        self.assertEqual(rows[-1][-1],"自动采样")
        self.assertEqual(repo.transcript(uuid4(),self.task,include_visual=True),[])

    def test_cloud_pgvector_and_reindex(self):
        index = IndexService()
        self.assertGreaterEqual(index.backfill(), 4)
        self.assertEqual(index.backfill(), 0)
        result = search(self.rows, "A golden retriever running on the beach", expand=False)
        self.assertFalse(result.ranks["BM25"])
        self.assertIn("pgvector", result.status)
        self.assertEqual(result.hits[0][1], "FRAME_DESCRIPTION")
        self.assertEqual(result.hits[0][2], 20000)

    def test_scope_point_and_type(self):
        self.assertFalse(SegmentRepository().evidence(uuid4(), self.task))
        ctx = ToolContext(self.session, self.video)
        tool = next(x for x in build_tools(ctx) if x.name == "search_video")
        result = tool.invoke(
            {"query": "数据透视表", "segment_type": "OCR", "start_ms": 10000, "end_ms": 11000}
        )
        self.assertIn("数据透视表", result)
        self.assertEqual([r["type"] for r in ctx.refs.values()], ["OCR"])
        self.assertIn(
            "没有匹配", tool.invoke({"query": "数据透视表", "segment_type": "OCR", "end_ms": 10000})
        )
