import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage
from openai import RateLimitError
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.resources import CapacityTimeout, slot
from videomind.runtime.telemetry import capture
from videomind.storage import cache


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(cache, "ROOT", Path(self.enterContext(TemporaryDirectory())))
        )
        self.enterContext(
            patch.dict(
                os.environ,
                VIDEOMIND_MODEL_WAIT_SECONDS="1",
                VIDEOMIND_VISION_CONCURRENCY="1",
            )
        )

    def test_vision_shared_quota_and_release(self):
        with (
            slot("OCR"),
            slot("LLM"),
            slot("ASR"),
            self.assertRaises(CapacityTimeout),
            slot("VLM"),
        ):
            self.fail()
        with slot("VLM"):
            pass

    def test_subprocess_obeys_same_quota(self):
        program = """
from pathlib import Path
import sys
from videomind.storage import cache
from videomind.runtime.resources import CapacityTimeout,slot
cache.ROOT = Path(sys.argv[1])
try:
    with slot("OCR"):
        sys.exit(2)
except CapacityTimeout:
    pass
"""
        with slot("VLM"):
            subprocess.run(
                [sys.executable, "-c", program, str(cache.ROOT)], timeout=10, check=True
            )

    def test_tool_binding_shares_the_turn_limit(self):
        raw = Mock()
        raw.bind_tools.return_value.invoke.return_value = AIMessage(content="ok")
        model = MeteredModel(raw, Usage(1))
        model.bind_tools([{"name": "read"}]).invoke([])
        self.assertEqual(model.remaining, 0)
        with self.assertRaises(ValueError):
            model.invoke([])

    def test_resumed_turn_never_restarts_clock_or_call_cap(self):
        from videomind.runtime.model import ModelDeadline

        with patch.dict(os.environ, VIDEOMIND_MODEL_TURN_SECONDS="10", VIDEOMIND_MAX_CALLS="12"):
            raw = Mock()
            usage = Usage.for_turn({"limit": 6, "calls": 3, "duration_ms": 10001})
            model = MeteredModel(raw, usage)
            self.assertEqual(usage.limit, 6)
            with self.assertRaises(ModelDeadline):
                model.invoke([])
            self.assertEqual(usage.calls, 3)
            raw.invoke.assert_not_called()

    def test_bounded_retry_counts_attempts(self):
        raw = Mock()
        err = RateLimitError(
            "limit",
            response=httpx.Response(429, request=httpx.Request("POST", "http://mock/")),
            body=None,
        )
        raw.invoke.side_effect = [err, AIMessage(content="ok"), err]
        m = MeteredModel(raw, Usage(3))
        with patch("videomind.runtime.model.sleep") as sleep, capture() as events:
            self.assertEqual(m.invoke([]).content, "ok")
            with self.assertRaises(RateLimitError):
                m.invoke([])
        sleep.assert_called_once()
        self.assertEqual(m.remaining, 0)
        self.assertEqual([e["status"] for e in events], ["error", "ok", "error"])
        self.assertTrue(all("queue_ms" in e for e in events))

    def test_model_log_excludes_data(self):
        raw = Mock()
        raw.invoke.return_value = AIMessage(
            content="private answer",
            usage_metadata={"input_tokens": 11, "output_tokens": 2, "total_tokens": 13},
        )
        with (
            patch.dict(os.environ, VIDEOMIND_MODEL_METRICS="1"),
            self.assertLogs("videomind.metrics", level="INFO") as logs,
        ):
            MeteredModel(raw, Usage()).invoke([])
        self.assertNotIn("private", logs.output[0])
        self.assertIn("input=11 output=2", logs.output[0])
