import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from videomind.video.online import canonical_url, display_source, is_bilibili_source

from evaluation.e2e import grade, run_cases, summary


class LinkTests(unittest.TestCase):
    def test_pages_and_tracking(self):
        url = "https://www.bilibili.com/video/BV1xG4y1F7nC"
        self.assertEqual(canonical_url(url + "/?spm=foo&p=02"), url + "?p=2")
        self.assertEqual(canonical_url(url), url + "?p=1")
        for host in ("www.bilibili.com", "bilibili.com", "m.bilibili.com"):
            self.assertEqual(canonical_url(host + "/video/BV1xG4y1F7nC/?p=2&vd_source=x"), url + "?p=2")
        self.assertEqual(canonical_url(url.replace("www.", "m.")), url + "?p=1")
        self.assertEqual(canonical_url(url.replace("https://www.", "http://")), url + "?p=1")
        self.assertEqual(
            canonical_url("https://bilibili.com/video/av12345?p=3&vd_source=x"),
            "https://www.bilibili.com/video/av12345?p=3",
        )
        for part in ("0", "-1", "", "2&p=1", "1.2", "abc", "1234567"):
            with self.assertRaises(ValueError):
                canonical_url(url + "?p=" + part)

    def test_only_bilibili_single_video_accepted(self):
        rejected = [
            "https://www.youtube.com/watch?v=oBt53YbR9Kk",
            "https://youtu.be/oBt53YbR9Kk",
            "https://www.youtube-nocookie.com/embed/oBt53YbR9Kk",
            "https://www.douyin.com/video/123",
            "https://example.org/video/BV1xG4y1F7nC",
            "https://cdn.example.com/demo.mp4",
            "https://www.bilibili.com.evil.org/video/BV1xG4y1F7nC",
            "https://evil.bilibili.com/video/BV1xG4y1F7nC",
            "https://user@www.bilibili.com/video/BV1xG4y1F7nC",
            "https://www.bilibili.com:8443/video/BV1xG4y1F7nC",
            "https://www.bilibili.com/bangumi/play/1",
            "https://www.bilibili.com/list/1",
            "https://live.bilibili.com/1",
            "https://www.bilibili.com/video/BV1xG4y1F7nC/extra",
            "https://www.bilibili.com/video/BV123",
            "ftp://www.bilibili.com/video/BV1xG4y1F7nC",
        ]
        for url in rejected:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    canonical_url(url)
        self.assertFalse(is_bilibili_source("https://www.youtube.com/watch?v=oBt53YbR9Kk"))
        self.assertTrue(is_bilibili_source("https://www.bilibili.com/video/BV1xG4y1F7nC?p=1"))

    def test_short_destination_checked(self):
        dest = "https://www.bilibili.com/video/BV1xG4y1F7nC?p=4"
        with patch("httpx.stream") as stream:
            stream.return_value.__enter__.return_value = httpx.Response(
                302, headers={"Location": dest}
            )
            self.assertEqual(canonical_url("https://b23.tv/abc"), dest)
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])
            for location in (
                "https://example.org",
                "https://b23.tv/other",
                "https://www.youtube.com/watch?v=oBt53YbR9Kk",
                "",
            ):
                with self.subTest(location=location):
                    stream.return_value.__enter__.return_value = httpx.Response(
                        302, headers={"Location": location} if location else {}
                    )
                    with self.assertRaises(ValueError):
                        canonical_url("https://b23.tv/abc")
            for url in ("https://b23.tv/abc?x=1", "https://b23.tv/", "https://b23.tv/" + "a" * 65):
                with self.assertRaises(ValueError):
                    canonical_url(url)

    def test_display_normalization_never_calls_network(self):
        with patch("httpx.stream", side_effect=AssertionError("history must not resolve short links")):
            self.assertEqual(display_source("https://www.youtube.com/watch?v=oBt53YbR9Kk"), None)
            self.assertEqual(
                display_source("https://m.bilibili.com/video/BV1xG4y1F7nC?p=2&spm=x"),
                "https://www.bilibili.com/video/BV1xG4y1F7nC?p=2",
            )
            self.assertEqual(display_source("https://b23.tv/abc"), None)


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
