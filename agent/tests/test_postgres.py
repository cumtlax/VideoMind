"""VIDEOMIND_TEST_DSN 仅指向已启用 vector 的测试库。"""
import os
import unittest
from argparse import Namespace
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from videomind.config import configure_memory, load_environment
from videomind.memory import Memory


class Encoder:
    def __init__(self, multilingual=False):
        self.multilingual = multilingual
        self.calls = []

    def encode(self, texts):
        self.calls.extend(texts)
        result = np.zeros((len(texts), 3 if self.multilingual else 2), dtype=np.float32)
        for i, text in enumerate(texts):
            result[i, int("布隆" in text or "幽灵" in text)] = 1
        return result


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = Path(self.enterContext(TemporaryDirectory())) / ".env"
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VIDEOMIND_POSTGRES_DSN", None)
        os.environ.pop("VIDEOMIND_SESSION", None)

    def test_local_defaults_do_not_leak(self):
        self.config.write_text('VIDEOMIND_SESSION=study\nVIDEOMIND_POSTGRES_DSN="dbname=first"', encoding="utf-8")
        load_environment(self.config)
        args = Namespace(session=None)
        configure_memory(args)
        self.assertEqual((args.session, args.memory_dsn),
                         ("study", "dbname=first"))
        os.environ.pop("VIDEOMIND_POSTGRES_DSN")
        os.environ.pop("VIDEOMIND_SESSION")
        independent = Namespace(session=None)
        with self.assertRaisesRegex(ValueError, "VIDEOMIND_POSTGRES_DSN"):
            configure_memory(independent)
        self.assertIsNone(independent.session)

    def test_override_session_and_connection(self):
        self.config.write_text('VIDEOMIND_SESSION=study\nVIDEOMIND_POSTGRES_DSN="dbname=first"', encoding="utf-8")
        load_environment(self.config)
        os.environ["VIDEOMIND_POSTGRES_DSN"] = "dbname=second"
        args = Namespace(session="other")
        configure_memory(args)
        self.assertEqual((args.session, args.memory_dsn), ("other", "dbname=second"))

    def test_invalid_config(self):
        for session in (" ", "s" * 65):
            os.environ["VIDEOMIND_SESSION"] = session
            with self.assertRaises(ValueError):
                configure_memory(Namespace(session=None))

    def test_no_silent_fallback(self):
        with patch.dict(os.environ, VIDEOMIND_POSTGRES_DSN=""):
            with self.assertRaisesRegex(ValueError, "VIDEOMIND_POSTGRES_DSN"):
                Memory(None, (), "student", media_id="a")


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class PostgresTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"]))
        self.session = uuid4().hex
        self.m = self.open()

    def open(self, media="first", suffix=""):
        m = self.enterContext(closing(Memory(None, (), self.session + suffix,
                                             media_id=media)))
        self.addCleanup(m.command, "/clear")
        self.addCleanup(m.command, "/unprofile")
        return m

    def test_anonymous_connection_cleanup(self):
        with closing(Memory(None, (), media_id="local")) as m:
            for i in range(4):
                m.save(f"演示{i}", "排序")
            turn = next(i for i, q, _ in m.archive.find() if q == "演示0")
            m.command(f"/forget-turn {turn}")
            self.assertNotIn("演示0", m.command("/recap"))
            self.assertIn("演示1", m.command("/recap"))
        with closing(Memory(None, (), media_id="local")) as m:
            self.assertFalse(m.rows(10))
        self.assertEqual(self.m.db.execute("SELECT count(*) FROM videomind.turns WHERE session=''").fetchone()[0], 0)

    def count_vectors(self):
        return self.m.db.execute("""SELECT count(*) FROM memory_vectors JOIN extracts USING(turn)
                                   WHERE media=%s AND session=%s""", self.m.scope).fetchone()[0]

    def test_reopen_semantic_beyond_window_and_forget(self):
        m = self.m
        m.save("布隆过滤器", "提前拒绝 [S0001]")
        m.save("幽灵记录", "证据不足")
        for i in range(105):
            m.save(f"课程{i}", "排序")
        enc = Encoder()
        self.assertFalse(m.archive.find("幽灵"))
        messages = m.context("幽灵", encoder=enc)
        self.assertIn("布隆", str(messages))
        self.assertNotIn("S0001", str(messages))
        self.assertEqual(self.count_vectors(), 104)
        reopened = self.open()
        fresh = Encoder()
        self.assertIn("布隆", reopened.command("/recap 幽灵", encoder=fresh))
        self.assertEqual(len(fresh.calls), 1)
        self.assertIn("布隆", reopened.command("/recap 幽灵", encoder=Encoder(True)))
        self.assertEqual(self.count_vectors(), 208)
        turn = m.archive.find("布隆")[0][0]
        def remaining():
            return m.db.execute("SELECT count(*) FROM memory_vectors WHERE turn=%s", (turn,)).fetchone()[0]

        self.assertEqual(remaining(), 2)
        self.open(suffix="other").command(f"/forget-turn {turn}")
        self.assertIn("布隆", m.command(f"/turn {turn}"))
        reopened.command(f"/forget-turn {turn}")
        self.assertEqual(remaining(), 0)
        self.assertEqual(self.count_vectors(), 206)
        self.assertNotIn("布隆", str(m.context("幽灵", encoder=enc)))
        m.command("/clear")
        self.assertFalse(m.rows(1))
        self.assertEqual(self.count_vectors(), 0)

    def test_scope_update_rollback_and_fallback(self):
        m = self.m
        m.command("/remember 初始")
        m.command("/remember 最新")
        m.command("/profile 用 Java")
        m.store("job", {"done": 1})
        with patch.object(m.archive, "sync", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            m.save("失败", "未提交", "job")
        self.assertFalse(m.rows(1))
        self.assertEqual(m.checkpoint("job"), {"done": 1})
        m.save("布隆过滤器", "节省查询", "job")
        m.save("例一", "排序")
        m.save("例二", "遍历")
        self.assertIsNone(m.checkpoint("job"))
        self.assertEqual(self.open().note(), "最新")
        other = self.open("second")
        self.assertEqual(other.profile(), "用 Java")
        self.assertFalse(other.note())
        self.assertFalse(other.recall("布隆", Encoder()))
        self.assertFalse(self.open(suffix="x").profile())
        with patch.object(Encoder, "encode", side_effect=RuntimeError), patch("sys.stderr"):
            self.assertIn("布隆", m.command("/recap 布隆", encoder=Encoder()))
        self.assertFalse(m.context("布隆", encoder=Encoder(), token_budget=1))
