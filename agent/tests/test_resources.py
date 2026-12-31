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

    def test_same_turn_coalesces_parallel_reads_without_serializing_other_queries(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from time import sleep

        from videomind.runtime.resources import turn_cache

        started = Barrier(2, timeout=3)
        calls = []

        @turn_cache
        def read(key):
            calls.append(key)
            started.wait()
            sleep(0.03)
            return key

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(read, ["a","a","b","b"])), ["a","a","b","b"])
        self.assertCountEqual(calls, ["a","b"])
        self.assertEqual(read("a"), "a")
        self.assertEqual(len(calls), 2)

    def test_failed_read_can_recover_and_turns_are_isolated(self):
        from videomind.runtime.resources import turn_cache

        call = Mock(side_effect=[ValueError("temporary"), "ok", "fresh"])
        first = turn_cache(call)
        with self.assertRaises(ValueError):
            first("query")
        self.assertEqual(first("query"), "ok")
        self.assertEqual(first("query"), "ok")
        self.assertEqual(turn_cache(call)("query"), "fresh")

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
