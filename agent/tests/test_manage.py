"""项目维护入口与清理保护。"""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import distribution
from io import StringIO
from unittest.mock import patch
from uuid import uuid4

from videomind.workflow.worker import run as run_worker

from scripts import manage


class ManagementTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(manage, "load_environment"))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_worker_entry(self):
        entries = {e.name: e for e in distribution("videomind-agent").entry_points}
        self.assertEqual(set(entries), {"videomind-worker"})
        self.assertIs(entries["videomind-worker"].load(), run_worker)

    def test_maintenance(self):
        with (
            patch.object(manage, "initialize") as init,
            patch.object(manage, "IndexService") as index,
        ):
            manage.run(["--init-db"])
            init.assert_called_once_with()
            index.assert_not_called()
            manage.run(["--reindex"])
            index.return_value.backfill.assert_called_once_with()

    def test_unsafe_combinations_are_rejected(self):
        with patch.object(manage, "cache_report") as report:
            for args in (
                [],
                ["--cache", "clean", "--apply"],
                ["--cache", "stats", "--apply"],
                ["--init-db", "--reindex"],
                ["--cache", "expired", "--video-id", str(uuid4())],
            ):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    manage.run(args)
            report.assert_not_called()

    def test_removal_is_preview_by_default(self):
        video = uuid4()
        with patch.object(manage, "cache_report") as report:
            manage.run(["--cache", "clean", "--video-id", str(video)])
            report.assert_called_once_with(
                video, expired=False, clean=True, apply=False
            )
            manage.run(["--cache", "expired", "--apply"])
            report.assert_called_with(None, expired=True, clean=True, apply=True)
