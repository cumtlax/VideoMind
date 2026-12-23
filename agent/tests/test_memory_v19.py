"""长期记忆的可见性、升级与检索行为。仅在测试库运行。"""

import unittest
from contextlib import closing
from unittest.mock import patch
from uuid import uuid4

from videomind.core.context import message_cost
from videomind.memory import Memory
from videomind.core.decision import video_task
from tests.test_learning import learn
from videomind.memory.policy import intent, referenced_item, score

from tests.test_postgres import Encoder as FakeEncoder


def text(messages):
    return "\n".join(m.content for m in messages)


class MemoryPolicyTests(unittest.TestCase):
    def test_strategy_and_aging(self):
        self.assertLess(intent("follow").limit, intent("review").limit)
        self.assertEqual(intent("reference", 2).ordinal, 2)
        self.assertEqual(referenced_item("1. 对象\n2. 互斥锁\n3. 过期", 2), "2. 互斥锁")

        def value(priority, days, kind="topic"):
            return score("缓存", "缓存", "锁", priority, days, 1, kind)

        self.assertGreater(value(3, 1), value(1, 1))
        self.assertGreater(value(1, 1), value(1, 90))
        self.assertGreater(value(1, 90, "review"), value(1, 90))

    def test_unsupported_preference_is_rejected(self):
        info = learn("开门见山", "讲解方式", "开门见山")
        self.assertEqual(info.signals("我更喜欢开门见山的答复").preferences["讲解方式"], "开门见山")
        with self.assertRaises(ValueError):
            info.signals("我喜欢听讲解")


class MemoryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.name = uuid4().hex
        self.m = self.open()
        self.addCleanup(self.m.command, "/clear")

    def open(self):
        return self.enterContext(closing(Memory(None, (), self.name, media_id="lecture")))

    def age_out(self):
        self.m.save("火星", "红色")
        self.m.save("水星", "行星")

    def test_full_text_and_different_wording(self):
        m = self.m
        m.save("课程", "介绍。" + "说明。" * 2200 + "阈值98765，布隆过滤器。")
        self.age_out()
        self.assertIn("98765", text(m.context("阈值98765")))
        self.assertNotIn("布隆", text(m.context("幽灵")))
        self.assertIn("布隆", text(m.context("幽灵", encoder=FakeEncoder())))
        turn = m.archive.find("阈值")[0][0]

        def count():
            return m.db.execute("SELECT count(*) FROM memory_passages WHERE turn=%s", (turn,)).fetchone()[0]

        self.assertGreater(count(), 0)
        m.command(f"/forget-turn {turn}")
        self.assertEqual(count(), 0)
        self.assertNotIn("布隆", text(m.context("幽灵", encoder=FakeEncoder())))

    def test_legacy_backfill_and_restart(self):
        m = self.m
        m.save("章节", "摘要。结尾阈值123456。")
        self.age_out()
        with m.db:
            m.db.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s", m.scope)
            m.db.execute("UPDATE extracts SET full_index=false WHERE media=%s AND session=%s", m.scope)
        for _ in range(2):
            self.assertIn("123456", self.open().command("/recap 阈值"))

    def test_correction_with_archived_turn_and_rollback(self):
        m = self.m
        m.save("缓存时间", "过期时间30秒。")
        self.age_out()
        turn = m.archive.find("缓存时间")[0][0]
        q = f"更正 #{turn} 过期时间应为60秒"
        self.assertNotIn("30秒", text(m.context(q, decision=video_task(correction=turn))))
        with patch.object(m.archive, "sync", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            m.save(q, "60秒", decision=video_task(correction=turn))
        self.assertIn("30秒", m.command("/recap 缓存"))
        m.save(q, "已核对，60秒。", decision=video_task(correction=turn))
        self.age_out()
        restored = self.open()
        self.assertIn("30秒", restored.command(f"/turn {turn}"))
        for result in (text(restored.context("缓存时间")), restored.command("/recap 缓存时间")):
            self.assertNotIn("30秒", result)
            self.assertIn("60秒", result)

    def test_question_does_not_dispute_and_no_invented_fact(self):
        self.m.save("有效期", "30秒")
        self.m.save("你刚才说错了吗？", "30秒")
        self.assertIn("30秒", text(self.m.context("有效期")))
        self.m.command("/clear")
        self.m.save("有效期", "30秒")
        self.m.save("你刚才说错了，其实是90秒", "证据不足", decision=video_task(correction=0))
        history = text(self.m.context("有效期"))
        self.assertNotIn("30秒", history)
        self.assertNotIn("90秒", history)

    def test_reference_keeps_item_in_budget(self):
        m = self.m
        m.save("有哪些方案", "第一种是加锁。" + "示例。" * 600 + "第二种是逻辑过期。第三种是其他。")
        history = m.context("第二种的优点呢？", budget=100, token_budget=90, decision=video_task(ordinal=2))
        self.assertIn("逻辑过期", text(history))
        self.assertNotIn("第三种", text(history))
        self.assertLessEqual(sum(map(message_cost, history)), 90)
        self.assertLessEqual(sum(len(x.content) for x in history), 100)
        m.save("原因", "互斥锁可以控制并发。但是开销无法确认。")
        self.assertIn("控制并发", text(m.context("原因")))
        self.assertNotIn("无法确认", text(m.context("原因")))

    def test_preferences_revoke_and_progress(self):
        m = self.m
        m.record_declaration("我更习惯看 Java 的例子", learn("我更习惯看 Java 的例子","示例语言","Java"))
        self.assertIn("Java", m.learning())
        m.record_declaration("以后不要再用 Python 举例了", learn("不要再用 Python 举例","撤销示例语言","Python"))
        self.assertIn("Java", m.learning())
        m.record_declaration("以后不要再用 Java 举例了", learn("不要再用 Java 举例","撤销示例语言","Java"))
        self.assertNotIn("Java", text(m.context("继续")))
        for i in range(23):
            m.record_declaration(f"算法{i}我已经懂了", learn(f"算法{i}我已经懂了","已掌握",f"算法{i}"))
        self.assertIn("算法0", m.learning())
        m.save("缓存穿透我还没懂", "访问不存在的键。", decision=learn("缓存穿透我还没懂","待复习","缓存穿透"))
        self.assertIn("待复习 缓存穿透", text(m.context("哪些知识待复习", budget=110, decision=video_task(recall="progress"))))
        m.record_declaration("缓存穿透我已经懂了", learn("缓存穿透我已经懂了","已掌握","缓存穿透"))
        self.assertNotIn("待复习", m.learning())

    def test_duplicate_and_trivial_turns(self):
        for q in ("合并测试", "合并测试", "好的"):
            self.m.save(q, "缓存命中", decision=video_task(importance=0 if q=="好的" else 1))
        self.age_out()
        self.assertEqual(len(self.m.recall("缓存命中", None)), 1)
        self.assertEqual(len(self.m.rows(10)), 5)

    def test_aging_soft_forget_and_priority(self):
        m = self.m
        m.save("重点讲索引", "索引", decision=video_task(importance=3))
        m.save("普通索引", "索引")
        self.age_out()
        self.assertEqual(m.recall("索引", None)[0][1], "重点讲索引")
        with m.db:
            m.db.execute(
                """UPDATE turns SET created_at=now()-interval '120 days'
                            WHERE media=%s AND session=%s""",
                m.scope,
            )
        self.assertEqual([q for _, q, _ in m.recall("", None)], ["重点讲索引"])
        self.assertIn("普通索引", str(m.recall("普通索引", None)))

    def test_concurrent_change_cannot_dispute_wrong_turn(self):
        m = self.m
        m.save("第一次", "旧回答")
        target = m.correction_target(0)[0]
        self.open().save("其他问题", "另一个回答")
        with self.assertRaisesRegex(ValueError, "会话发生变化"):
            m.save("你刚才说错了", "新答复", expected_target=target, decision=video_task(correction=0))
        self.assertEqual(len(m.rows(5)), 2)
        self.assertIn("另一个回答", text(m.context("继续")))

    def test_disputed_turn_vector_is_withdrawn_and_not_restored(self):
        m = self.m
        m.save("布隆过滤器", "旧结论")
        self.age_out()
        turn = m.recall("幽灵", FakeEncoder())[0][0]
        m.save(f"纠正 #{turn} 原回答有误", "证据不足", decision=video_task(correction=turn))
        self.assertIn("被质疑", m.command(f"/turn {turn}"))
        self.assertNotIn("旧结论", text(m.context("幽灵", encoder=FakeEncoder())))
        replacement = m.db.active_turn()[0]
        m.command(f"/forget-turn {replacement}")
        self.assertNotIn("旧结论", text(self.open().context("布隆过滤器")))

    def test_dynamic_context_budget_and_duplicate_aliases(self):
        m = self.m
        for i in range(8):
            m.save(f"缓存问题{i}", f"缓存答案{i}")

        def hits(query, kind="topic"):
            return sum((x.id or "").startswith("vm-recap-") for x in m.context(query, decision=video_task(recall=kind)))

        self.assertEqual(hits("刚才这个缓存", "follow"), 1)
        self.assertEqual(hits("缓存"), 3)
        self.assertEqual(hits("回顾之前的缓存", "review"), 5)
