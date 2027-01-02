"""规划边界、证据覆盖与修订回归，使用本地替身。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from videomind.context.session import ToolContext
from videomind.core.planner import TurnInput, TurnPlan, question_text
from videomind.core.tools import channel_summary


class TurnPolicyTests(unittest.TestCase):
    def test_url_parameters_are_not_questions(self):
        self.assertEqual(
            question_text("https://example.org/v?p=2 谁主持？谁先走？"),
            "谁主持？谁先走？",
        )

    def test_continuous_speech_is_not_sparse(self):
        row = SimpleNamespace(
            id=uuid4(), task_id=uuid4(), status="READY", duration_ms=600000
        )
        ctx = ToolContext(uuid4(), row.id, question="字幕、口述和环境音")
        with (
            patch.object(ctx, "select", return_value=row),
            patch("videomind.core.tools.SegmentRepository") as repo,
        ):
            repo.return_value.evidence.return_value = [
                (uuid4(), "ASR", i * 5000, (i + 1) * 5000, "口述") for i in range(120)
            ]
            self.assertEqual(channel_summary(ctx, row)["asr_ms"], 600000)

    def test_scope_does_not_cross_task_versions(self):
        video = uuid4()
        old = SimpleNamespace(id=video, task_id=uuid4())
        ctx = ToolContext(uuid4(), video)
        ctx.videos = lambda: [SimpleNamespace(id=video, task_id=uuid4())]
        with self.assertRaisesRegex(ValueError, "变化"):
            TurnInput.read("只看第一段视频").bind(TurnPlan("fact"), ctx, [old])

    def test_pinned_request_cannot_change_video(self):
        row = SimpleNamespace(id=uuid4(), task_id=uuid4())
        ctx = ToolContext(uuid4(), row.id, pinned={str(row.id): str(row.task_id)})
        ctx.videos = lambda: [row]
        plan = TurnInput.read("分析当前视频").bind(TurnPlan("fact"), ctx, [row])
        self.assertEqual(plan.video, str(row.id))
        with self.assertRaises(ValueError):
            ctx.check_target(SimpleNamespace(id=uuid4(), task_id=uuid4()))
