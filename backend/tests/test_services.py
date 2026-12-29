"""不启动 Web 应用或数据库，独立测试服务和传输边界。"""

import unittest
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

from backend.core.exceptions import ServiceError
from backend.core.sse import cursor, event_id, stream_answer
from backend.services import videos


class ServiceTests(unittest.TestCase):
    def test_cancel_uses_checked_task_and_handles_conflict(self):
        video, task = uuid4(), uuid4()
        space = Mock()
        space.video_task.return_value = {"status": "PENDING", "task_id": task}
        space.cancel_video.return_value = False
        with self.assertRaises(ServiceError) as caught:
            videos.cancel(space, video, None)
        self.assertEqual(caught.exception.status_code, 409)
        space.cancel_video.assert_called_once_with(video, task)

    def test_submission_masks_internal_error(self):
        with (
            patch.object(videos, "submit_task", side_effect=ValueError("private path")),
            self.assertRaises(ServiceError) as caught,
        ):
            videos.submit_source(Mock(), uuid4(), "input")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertNotIn("private path", caught.exception.detail)

    def test_cursor_roundtrip_preserves_timestamp_and_id(self):
        stamp = datetime(2026, 1, 1, 1, 2, 3, 456, tzinfo=timezone(timedelta(hours=8)))
        key = uuid4()
        self.assertEqual(cursor(event_id((stamp, key))), (stamp.astimezone(UTC), key))


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_service_error_after_progress(self):
        def run(progress):
            progress({"stage": "analyze"})
            raise ServiceError(409, "busy")

        packets = [packet async for packet in stream_answer(run)]
        self.assertEqual(len(packets), 2)
        self.assertIn("event: agent.progress", packets[0])
        self.assertIn("event: agent.error", packets[1])
        self.assertIn('"status":409', packets[1])
