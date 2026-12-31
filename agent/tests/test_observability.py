import io
import json
import logging
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from uuid import uuid4

from videomind.runtime.observability import JsonLog, span, span_id, trace, trace_id
from videomind.runtime.telemetry import measure
from videomind.workflow.coverage import AwaitVideo


class ObservationTests(unittest.TestCase):
    def setUp(self):
        output = io.StringIO()
        handler = logging.StreamHandler(output)
        handler.setFormatter(JsonLog("test"))
        logger = logging.getLogger("videomind.events")
        old = (logger.handlers, logger.level, logger.propagate)

        def restore():
            logger.handlers = old[0]
            logger.setLevel(old[1])
            logger.propagate = old[2]

        self.addCleanup(restore)
        logger.handlers = [handler]
        logger.setLevel(logging.INFO)
        logger.propagate = False
        self.output = output

    def records(self):
        return [json.loads(s) for s in self.output.getvalue().splitlines()]

    def test_untrusted_fields_and_error_text_excluded(self):
        with (
            trace("not-an-id") as identifier,
            self.assertRaises(ValueError),
            span("chat"),
            measure("tool", name="search_video", args={"query": "PRIVATE"}) as item,
        ):
            item["result"] = "PRIVATE"
            raise ValueError("PRIVATE")
        self.assertNotIn("PRIVATE", self.output.getvalue())
        tool, chat = self.records()
        self.assertRegex(identifier, "^[a-f0-9]{32}$")
        self.assertEqual(tool["parent_span_id"], chat["span_id"])
        self.assertEqual(tool["trace_id"], identifier)
        self.assertEqual(tool["error"], "ValueError")
        self.assertIsNone(trace_id())

    def test_nested_parallel_context_and_restoration(self):
        def work():
            with measure("model", stage="respond", model="mock") as event:
                event.update(input_tokens=9, output_tokens=3)

        with ThreadPoolExecutor(4) as pool:
            futures = []
            for i in range(8):
                with trace(uuid4()) as current, span("chat"):
                    futures.append(
                        (current, span_id(), pool.submit(copy_context().run, work))
                    )
            for _, _, future in futures:
                future.result()
            self.assertIsNone(pool.submit(trace_id).result())
        models = {e["trace_id"]: e for e in self.records() if e["event"] == "model"}
        self.assertEqual(len(models), 8)
        for current, parent, _ in futures:
            self.assertEqual(models[current]["parent_span_id"], parent)
            self.assertEqual(models[current]["input_tokens"], 9)

    def test_wait_is_not_tool_failure(self):
        with (
            trace(),
            self.assertRaises(AwaitVideo),
            measure("tool", name="get_video_content"),
        ):
            raise AwaitVideo(SimpleNamespace(task_id=uuid4()), "full")
        self.assertEqual(self.records()[0]["status"], "waiting")

    def test_non_success_asr_status(self):
        with trace(), measure("asr") as event:
            event["http_status"] = 429
        self.assertEqual(self.records()[0]["status"], "error")
