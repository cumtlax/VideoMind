import json
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2
from langchain_openai import ChatOpenAI

from videomind.core.agent import ask
from videomind.core.evidence import render
from videomind.video.media import read_srt, interval
from videomind.rag.retrieval import search

ROOT = Path(__file__).resolve().parents[2] / "examples"
cues = read_srt(ROOT / "demo.srt")


class TestAgent(unittest.TestCase):
    def test_time_and_search(self):
        self.assertEqual(search(cues, "缓存穿透 空值缓存")[0].id, "S0002")
        self.assertEqual(search(cues, "烤面包"), [])
        self.assertEqual(interval(cues, 3, 7), [cues[1]])

    def test_unverified(self):
        for key, quote in [("S0001", "今天"), ("S0002", "60 分钟")]:
            with self.assertRaises(ValueError):
                render(json.dumps(dict(answer="错误", sources=[dict(id=key, quote=quote)])),
                       {"S0002": cues[1]})
        self.assertIn("不足", render('{"answer":"猜测","sources":[]}', {}))

    def test_tool_loop(self):
        client = ChatOpenAI(api_key="dummy", base_url="https://example.invalid/v1", model="test")
        calls = [
            ("search_video", {"query": "锁"}),
            ("get_transcript", {"start": 12, "end": 16}),
            ("get_frames", {"timestamps": [14]}),
        ]
        requests = []

        def respond(_, request, **kwargs):
            body = json.loads(request.content)
            i = len(requests)
            requests.append(body)
            msg = {"role": "assistant", "content": ""}
            if i < len(calls):
                name, args = calls[i]
                msg["tool_calls"] = [{"id": f"call{i}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}]
            else:
                msg["content"] = json.dumps({"answer": "30 秒", "sources": [{"id": "F1"}]})
            return httpx2.Response(200, request=request, json={
                "id": "test", "model": "test", "created": 1, "object": "chat.completion",
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if i < len(calls) else "stop"}]})

        with patch.object(httpx2.Client, "send", respond):
            result = ask(client, cues, "锁多久过期？", ROOT / "demo.mp4", include_evidence=True)
        self.assertIn("00:00:14.000", result)
        messages = requests[-1]["messages"]
        self.assertTrue(messages[-1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,/9j"))
        self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"],
                         ["call0", "call1", "call2"])
