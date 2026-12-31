"""离线调用链基准。真实规划与核验流程，使用固定资料和固定延迟的模型替身。"""

import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import Mock, patch
from uuid import UUID

from langchain_core.messages import AIMessage
from videomind.context.session import ToolContext
from videomind.context.tokens import tokens
from videomind.core import prompts
from videomind.core.agent import VideoAgent
from videomind.core.evidence import review
from videomind.rag.hybrid import SearchResult
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.telemetry import capture
from videomind.storage import cache
from videomind.storage.models import SessionVideo

WAIT_MS = 25
FACTS = {"1": "在室内测量", "2": "在室外测量", "3": "在实验室测量"}


def trial(count):
    rows = [
        SessionVideo(
            UUID(int=n),
            f"测试{n}",
            10000,
            UUID(int=n + 10),
            "READY",
            "READY",
            1,
            1,
            None,
            [[0, 10000]],
            "LOCAL",
            n == 1,
        )
        for n in range(1, count + 1)
    ]
    ctx = ToolContext(UUID(int=100), rows[0].id)
    ctx.videos = lambda: rows
    fact = {str(i): FACTS[str(i)] for i in range(1, count + 1)}
    questions = {k: "测试环境" for k in fact}
    request = (
        "对比视频" + "、".join(fact) + "的测试环境" if count > 1 else "在哪个环境测量？"
    )
    draft = {"analysis": "场景不同，不能直接排名。", "basis": fact}
    output = []

    def lookup(conversation, task, *args, **kwargs):
        n = task.int - 10
        hits = [(UUID(int=n + 20), "ASR", 0, 1000, fact[str(n)])]
        return hits, SearchResult(hits, "offline", {})

    def respond(messages, **kwargs):
        sleep(WAIT_MS / 1000)
        prompt = messages[0].content
        if prompt.startswith(prompts.PLAN_TURN):
            data = (
                {"mode": "fact", "query": "测试环境"}
                if count == 1
                else {"mode": "compare", "targets": list(range(1, count + 1))}
            )
            if count > 1 and "per_video" in prompt:
                data["per_video"] = [
                    {"video": int(k), "question": q} for k, q in questions.items()
                ]
        elif prompt.startswith(prompts.PLAN_COMPARISON):
            data = questions
        elif prompt.startswith(prompts.CHECK_GAPS):
            data = {"missing": []}
            if "basis" in prompt:
                data.update(draft)
        elif prompt.startswith(prompts.CHECK_SYNTHESIS):
            data = {"supported": True}
        elif prompt.startswith(prompts.SYNTHESIS):
            data = draft
        elif prompt.startswith(prompts.REVIEW):
            data = {"verdict": "supported"}
        else:
            matches = [t for t in fact.values() if t in str(messages)]
            if len(matches) != 1:
                raise AssertionError("子题来源混入或丢失")
            data = {"answer": matches[0], "sources": [{"id": "S0001"}]}
        text = json.dumps(data, ensure_ascii=False)
        output.append(tokens(text))
        return AIMessage(content=text)

    fake = Mock()
    fake.invoke.side_effect = respond
    fake.bind_tools.return_value.invoke.side_effect = respond
    memory = Mock(visible_turns=(), previous_question="")
    memory.build.return_value = ([], "")
    agent = VideoAgent(MeteredModel(fake, Usage()), ctx)
    with patch.object(ctx, "lookup", side_effect=lookup), capture() as events:
        start = perf_counter()
        answer = agent.ask(request, memory=memory)
        elapsed = (perf_counter() - start) * 1000
    if any(t not in answer for t in fact.values()) or len(agent.evidence) != count:
        raise AssertionError("答案或来源缺失")
    if count > 1 and draft["analysis"] not in answer:
        raise AssertionError("归纳缺失")
    calls = [e for e in events if e["kind"] == "model"]
    return {
        "calls": len(calls),
        "estimated_input": sum(e["estimated_tokens"] for e in calls),
        "estimated_output": sum(output),
        "elapsed_ms": round(elapsed, 2),
        "stages": dict(Counter(e["stage"] for e in calls)),
    }


def repeated_table():
    text = "|编号|平均功耗(mW)|平均帧率(FPS)|\n|---|---|---|\n" + "\n".join(
        f"|设备{i}|{3000 + i}|{55 + i / 100}|" for i in range(25)
    )
    claims = [
        {
            "answer": f"设备{i}平均功耗{3000 + i}毫瓦",
            "sources": [
                {
                    "video": 1,
                    "type": "OCR",
                    "start_ms": 1500,
                    "end_ms": 1501,
                    "excerpt": text,
                }
            ],
        }
        for i in range(4)
    ]
    fake = Mock()
    fake.invoke.return_value = AIMessage(content='{"verdict":"supported"}')
    with capture() as events:
        review(MeteredModel(fake, Usage()), "四台设备的功耗分别是多少？", claims)
    return events[0]["estimated_tokens"]


def main():
    results = {}
    with TemporaryDirectory() as tmp, patch.object(cache, "ROOT", Path(tmp)):
        table_input = repeated_table()
        for n in (1, 2, 3):
            trial(n)
            samples = [trial(n) for _ in range(5)]
            results[n] = {
                k: median(s[k] for s in samples) for k in samples[0] if k != "stages"
            }
            results[n]["stages"] = samples[0]["stages"]
    print(
        json.dumps(
            {
                "simulated_ms_per_call": WAIT_MS,
                "trials": 5,
                "repeated_table_input": table_input,
                "medians": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
