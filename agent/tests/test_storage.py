"""存储边界的无数据库单元测试。"""

import os
import unittest
from unittest.mock import patch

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
            "users", "conversations", "videos", "video_tasks", "video_parts",
            "video_segments", "video_vectors", "messages", "file_cleanup",
            "algorithm_examples", "visualizations", "learning_notes",
        ):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table} (", text)
        self.assertEqual(text.count("CREATE TABLE"), 12)
        self.assertIn("visualizations_first_slot", text)
        self.assertIn("visualizations_request", text)
        self.assertIn("public.vector NOT NULL", text)
        self.assertIn("WAITING_FOR_VIDEO", text)
        self.assertIn("UNIQUE(task_id, part_number)", text)
        self.assertIn("UNIQUE(segment_id, model)", text)


if __name__ == "__main__":
    unittest.main()
