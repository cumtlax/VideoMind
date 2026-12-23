"""VIDEOMIND_TEST_DSN 仅指向已启用 vector 的测试库。"""
from contextlib import closing
from argparse import Namespace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from videomind.cli import configure_memory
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
        self.config = Path(self.enterContext(TemporaryDirectory())) / "postgres.toml"
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VIDEOMIND_POSTGRES_DSN", None)

    def test_local_defaults_do_not_leak(self):
        self.config.write_text('session="study"\ndsn="dbname=first"', encoding="utf-8")
        args = Namespace(memory_backend=None, session=None)
        configure_memory(args, self.config)
        self.assertEqual((args.memory_backend, args.session, args.memory_dsn),
                         ("postgres", "study", "dbname=first"))
        self.assertNotIn("VIDEOMIND_POSTGRES_DSN", os.environ)
        independent = Namespace(memory_backend=None, session=None)
        configure_memory(independent, None)
        self.assertEqual(independent.memory_backend, "sqlite")
        self.assertIsNone(independent.session)

    def test_override_session_and_connection(self):
        self.config.write_text('session="study"\ndsn="dbname=first"', encoding="utf-8")
        os.environ["VIDEOMIND_POSTGRES_DSN"] = "dbname=second"
        args = Namespace(memory_backend=None, session="other")
        configure_memory(args, self.config)
        self.assertEqual((args.session, args.memory_dsn), ("other", "dbname=second"))

    def test_invalid_config_and_sqlite_override(self):
        for data in ['session=1', 'session="study"\ndsn=42', 'dsn="invalid']:
            self.config.write_text(data, encoding="utf-8")
            with self.assertRaises(ValueError):
                configure_memory(Namespace(memory_backend=None, session=None), self.config)
            args = Namespace(memory_backend="sqlite", session=None)
            configure_memory(args, self.config)
            self.assertIsNone(args.memory_dsn)
            self.assertIsNone(args.session)

    def test_no_silent_fallback(self):
        with self.assertRaisesRegex(ValueError, "--session"):
            Memory(None, (), media_id="a", backend="postgres")
        with patch.dict(os.environ, VIDEOMIND_POSTGRES_DSN=""):
            with self.assertRaisesRegex(ValueError, "VIDEOMIND_POSTGRES_DSN"):
                Memory(None, (), "student", media_id="a", backend="postgres")

    def test_forget_sqlite(self):
        with closing(Memory(None, (), media_id="local")) as m:
            for i in range(4):
                m.save(f"演示{i}", "排序")
            m.command("/forget-turn 1")
            self.assertNotIn("演示0", m.command("/recap"))
            self.assertNotIn("演示0", m.command("/history"))
            self.assertIn("演示1", m.command("/recap"))


@unittest.skipUnless(os.getenv("VIDEOMIND_TEST_DSN"), "需要独立 pgvector 测试库")
class PostgresTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, VIDEOMIND_POSTGRES_DSN=os.environ["VIDEOMIND_TEST_DSN"]))
        self.session = uuid4().hex
        self.m = self.open()

    def open(self, media="first", suffix=""):
        m = self.enterContext(closing(Memory(None, (), self.session + suffix,
                                             media_id=media, backend="postgres")))
        self.addCleanup(m.command, "/clear")
        self.addCleanup(m.command, "/unprofile")
        return m

    def count_vectors(self):
        return self.m.db.execute("""SELECT count(*) FROM memory_vectors JOIN extracts USING(turn)
                                   WHERE media=? AND session=?""", self.m.scope).fetchone()[0]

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
            return m.db.execute("SELECT count(*) FROM memory_vectors WHERE turn=?", (turn,)).fetchone()[0]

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
