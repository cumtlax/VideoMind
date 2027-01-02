"""存储边界的无数据库单元测试。"""

import os
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from videomind.storage.database import schema_file, schema_name


class StorageTests(unittest.TestCase):
    def test_schema_name_has_safe_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(schema_name(), "videomind_v24")

    def test_schema_name_rejects_dynamic_sql(self):
        with (
            patch.dict(os.environ, {"VIDEOMIND_SCHEMA": "videomind;DROP TABLE users"}),
            self.assertRaises(ValueError),
        ):
            schema_name()

    def test_schema_contains_exact_tables_and_constraints(self):
        text = schema_file().read_text(encoding="utf8")
        for table in (
            "users", "conversations", "videos", "video_tasks",
            "video_segments", "video_vectors", "messages", "file_cleanup",
            "visualizations", "learning_notes",
        ):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table} (", text)
        self.assertEqual(text.count("CREATE TABLE"), 10)
        self.assertIn("visualizations_first_slot", text)
        self.assertNotIn("visualizations_request", text)
        self.assertIn("public.vector NOT NULL", text)
        self.assertIn("WAITING_FOR_VIDEO", text)
        self.assertNotIn("video_parts", text)
        self.assertIn("UNIQUE(segment_id, model)", text)


@unittest.skipUnless(os.environ.get("VIDEOMIND_TEST_DSN"), "需要独立测试库")
class LegacyUpgradeTests(unittest.TestCase):
    def test_initialize_upgrades_legacy_segmented_schema(self):
        import psycopg

        from videomind.storage import learning
        from videomind.storage.database import connection, initialize

        dsn = os.environ["VIDEOMIND_TEST_DSN"]
        schema = "legacy_" + uuid4().hex
        fixture = Path(__file__).parent / "fixtures" / "legacy_init.sql"
        cid, uid, vid, tid, pid, sid, mid = (uuid4() for _ in range(7))
        with psycopg.connect(dsn, autocommit=True) as conn:
            conn.execute(f'CREATE SCHEMA "{schema}"')
            conn.execute(f'SET search_path TO "{schema}"')
            conn.execute(fixture.read_text(encoding="utf8"))
            conn.execute(
                "INSERT INTO users(id,external_key) VALUES(%s,'legacy-user')", (uid,)
            )
            conn.execute(
                "INSERT INTO conversations(id,user_id,title) VALUES(%s,%s,'旧会话')", (cid, uid)
            )
            conn.execute(
                "INSERT INTO videos(id,source,source_type,title) VALUES(%s,'legacy.mp4','LOCAL','旧视频')",
                (vid,),
            )
            conn.execute(
                """INSERT INTO video_tasks(id,video_id,conversation_id,status,config_fingerprint,
                       total_parts,completed_parts) VALUES(%s,%s,%s,'PARTIAL','fp',1,1)""",
                (tid, vid, cid),
            )
            conn.execute(
                """INSERT INTO video_parts(id,task_id,video_id,part_number,start_ms,end_ms,status)
                       VALUES(%s,%s,%s,0,0,9000,'READY')""",
                (pid, tid, vid),
            )
            conn.execute(
                """INSERT INTO video_segments(id,video_id,part_id,segment_type,source_start_ms,
                       source_end_ms,content) VALUES(%s,%s,%s,'ASR',0,1000,'旧片段')""",
                (sid, vid, pid),
            )
            conn.execute(
                """INSERT INTO messages(id,conversation_id,role,content,required_coverage,
                       requested_start_ms,corrected_by) VALUES(%s,%s,'USER','旧问题','{"signature":"s"}',0,%s)""",
                (mid, cid, uuid4()),
            )
            conn.execute(
                """INSERT INTO algorithm_examples(id,conversation_id,algorithm,variant)
                       VALUES(%s,%s,'binary_search','closed')""",
                (uuid4(), cid),
            )
        with patch.dict(
            os.environ, VIDEOMIND_POSTGRES_DSN=dsn, VIDEOMIND_SCHEMA=schema
        ):
            initialize()
            with connection() as db:
                tables = {
                    r[0] for r in db.execute(
                        "SELECT tablename FROM pg_tables WHERE schemaname=current_schema()"
                    )
                }
                self.assertNotIn("video_parts", tables)
                self.assertNotIn("algorithm_examples", tables)
                self.assertEqual(
                    db.execute("SELECT status FROM video_tasks WHERE id=%s", (tid,)).fetchone()[0],
                    "FAILED",
                )
                self.assertEqual(
                    db.execute("SELECT task_id FROM video_segments WHERE id=%s", (sid,)).fetchone()[0],
                    tid,
                )
                spec = db.execute("SELECT request_spec FROM messages WHERE id=%s", (mid,)).fetchone()[0]
                self.assertEqual(spec, {"signature": "s"})
                cols = {
                    r[0] for r in db.execute(
                        """SELECT column_name FROM information_schema.columns
                           WHERE table_schema=current_schema() AND table_name='visualizations'"""
                    )
                }
                self.assertFalse({"example_id", "request_id", "revision", "base_revision", "code", "spec"} & cols)
            # 再次执行保持幂等
            initialize()
            refs = learning.persist  # 确保学习存储可正常导入使用
            self.assertTrue(callable(refs))


if __name__ == "__main__":
    unittest.main()
