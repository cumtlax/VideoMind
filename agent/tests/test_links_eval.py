import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from videomind.video.online import canonical_url

from evaluation.e2e import grade, run_cases, summary


class LinkTests(unittest.TestCase):
    def test_pages_and_tracking(self):
        url = "https://www.bilibili.com/video/BV1xG4y1F7nC"
        self.assertEqual(canonical_url(url + "/?spm=foo&p=02"), url + "?p=2")
        self.assertEqual(canonical_url(url), url + "?p=1")
        for part in ("0", "-1", "", "2&p=1", "1.2", "abc"):
            with self.assertRaises(ValueError):
                canonical_url(url + "?p=" + part)

    def test_short_destination_checked(self):
        dest = "https://www.bilibili.com/video/BV1xG4y1F7nC?p=4"
        with patch("httpx.stream") as stream:
            stream.return_value.__enter__.return_value = httpx.Response(
                302, headers={"Location": dest}
            )
            self.assertEqual(canonical_url("https://b23.tv/abc"), dest)
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])
            stream.return_value.__enter__.return_value = httpx.Response(
                302, headers={"Location": "https://example.org"}
            )
            with self.assertRaises(ValueError):
                canonical_url("https://b23.tv/abc")


class ProtocolTests(unittest.TestCase):
    def test_mismatch_and_no_truth(self):
        gold = {
            "expected": ["60 秒"],
            "evidence": [{"video_id": "one", "start_ms": 1, "end_ms": 10}],
        }
        reply = {
            "answer": "60 秒",
            "status": "COMPLETED",
            "evidence": [{"video_id": "two", "start_ms": 1, "end_ms": 5}],
        }
        self.assertEqual(grade(gold, reply), "证据不匹配")
        self.assertEqual(grade({}, reply), "未核验")
        self.assertEqual(grade(gold, dict(reply, status="WAITING_FOR_VIDEO")), "未完成")

    def test_reject_duplicate_before_sending(self):
        case = {"id": "q", "conversation_id": str(uuid4()), "question": "test"}
        with self.assertRaises(ValueError):
            run_cases(None, {"cases": [case, case]})

    def test_stream_ends_on_result_and_does_not_resend(self):
        cid, vid = str(uuid4()), str(uuid4())
        paper = {
            "cases": [
                {
                    "id": "q",
                    "question": "时间",
                    "conversation_id": cid,
                    "video_id": vid,
                    "expected": ["60 秒"],
                }
            ]
        }
        calls = []

        def handle(request):
            if request.method == "GET":
                return httpx.Response(
                    200, json=[{"id": vid, "status": "READY", "task_id": "t"}]
                )
            calls.append(request)
            return httpx.Response(
                200,
                text=(
                    'event: agent.progress\ndata: {"stage":"context"}\n\n'
                    'event: agent.result\ndata: {"turn_id":"x","status":"COMPLETED","answer":"60 秒",'
                    '"evidence":[],"usage":{"duration_ms":12}}\n\n'
                ),
            )

        with httpx.Client(
            base_url="http://test", transport=httpx.MockTransport(handle)
        ) as client:
            row = run_cases(client, paper)[0]
        self.assertEqual(row["grade"], "通过")
        self.assertLessEqual(row["first_progress_ms"], row["client_ms"])
        self.assertEqual(len(calls), 1)

    def test_cost_and_missing_usage(self):
        row = {
            "grade": "通过",
            "client_ms": 8,
            "usage": {
                "calls": 1,
                "measured": 1,
                "input_tokens": 100,
                "output_tokens": 50,
            },
        }
        rates = {"input": 1, "output": 2}
        self.assertAlmostEqual(
            summary([row], rates)["measured_llm_estimate_cny"], 0.0002
        )
        row["usage"]["measured"] = 0
        report = summary([row, {"grade": "请求异常"}], rates)
        self.assertIsNone(report["measured_llm_estimate_cny"])
        self.assertEqual(report["incomplete"], 1)
        self.assertEqual(report["scored"], 1)
