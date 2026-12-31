"""HTTP 问答回归。默认隔离模拟，显式 --live-paper 才向本机服务提交试题。"""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import UUID, uuid4

import httpx


def ask(client, route, body):
    start = perf_counter()
    first = None
    event = ""
    with client.stream(
        "POST", route, headers={"Accept": "text/event-stream"}, json=body
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            if not line.startswith("data:"):
                continue
            elapsed = round((perf_counter() - start) * 1000, 2)
            data = json.loads(line[5:])
            if event == "agent.progress" and first is None:
                first = elapsed
            if event == "agent.error":
                raise RuntimeError(f"agent.error {data.get('status')}")
            if event == "agent.result":
                return data, elapsed, first
    raise RuntimeError("SSE 未返回最终事件")


def grade(case, reply):
    if reply["status"] != "COMPLETED":
        return "未完成"
    answer = reply["answer"].strip()
    if not case.get("expected"):
        return "未核验"
    if answer not in case["expected"]:
        return "不匹配"
    for target in case.get("evidence", []):
        if not any(
            ref["video_id"] == target["video_id"]
            and ref["start_ms"] < target["end_ms"]
            and max(ref["end_ms"], ref["start_ms"] + 1) > target["start_ms"]
            for ref in reply["evidence"]
        ):
            return "证据不匹配"
    return "通过"


def run_cases(client, paper, *, buffered=False):
    rows = []
    ids = set()
    rates = paper.get("rates")
    if rates is not None and (
        not isinstance(rates, dict)
        or any(
            type(rates.get(k)) not in (int, float)
            or not math.isfinite(rates[k])
            or rates[k] < 0
            for k in ("input", "output")
        )
    ):
        raise ValueError("请填写有效的主模型输入和输出单价")
    if not paper["cases"]:
        raise ValueError("试卷不能为空")
    for case in paper["cases"]:
        UUID(case["conversation_id"])
        if not case.get("question", "").strip():
            raise ValueError("问题不能为空")
        if case["id"] in ids or not isinstance(case.get("expected", []), list):
            raise ValueError("题号重复或参考答案不是数组")
        if any(
            not isinstance(x, str) or not x.strip() for x in case.get("expected", [])
        ):
            raise ValueError("参考答案必须是非空字符串")
        if case.get("video_id"):
            UUID(case["video_id"])
        for ref in case.get("evidence", []):
            UUID(ref["video_id"])
            if not 0 <= ref["start_ms"] < ref["end_ms"]:
                raise ValueError("无效证据时间区间")
        ids.add(case["id"])
    for case in paper["cases"]:
        route = f"/api/conversations/{UUID(case['conversation_id'])}"
        body = {
            "request_id": str(uuid4()),
            "content": case["question"],
            "video_id": case.get("video_id"),
            "vision": case.get("vision", False),
        }
        row = {
            "id": case["id"],
            "question": case["question"],
            "request_id": body["request_id"],
        }
        rows.append(row)
        try:
            videos = client.get(route + "/videos").raise_for_status().json()
            ready = {v["id"]: v["task_id"] for v in videos if v["status"] == "READY"}
            required = {e["video_id"] for e in case.get("evidence", [])}
            if body["video_id"]:
                required.add(body["video_id"])
            if not required.issubset(ready) or (
                case.get("task_id") and ready.get(body["video_id"]) != case["task_id"]
            ):
                row["grade"] = "视频不匹配"
                continue
            reply, elapsed, first = ask(client, route + "/messages", body)
            usage = reply["usage"]
            row.update(
                grade=grade(case, reply),
                task_ids={vid: ready[vid] for vid in required},
                turn_id=reply["turn_id"],
                answer=reply["answer"],
                evidence=reply["evidence"],
                trace_id=reply.get("trace_id"),
                usage=usage,
                client_ms=elapsed,
                first_progress_ms=None if buffered else first,
                server_ms=usage["duration_ms"],
            )
        except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
            row.update(grade="请求异常", error=type(exc).__name__)
    return rows


def summary(rows, rates):
    times = sorted(
        r["client_ms"] for r in rows if "client_ms" in r and r["grade"] != "未完成"
    )
    scored = [r for r in rows if r["grade"] in ("通过", "不匹配", "证据不匹配")]
    known = [r["usage"] for r in rows if "usage" in r]
    inputs = sum(u["input_tokens"] for u in known)
    outputs = sum(u["output_tokens"] for u in known)
    missing = sum(u["calls"] - u["measured"] for u in known)
    cost = None
    if rates and known and not missing and len(times) == len(known) == len(rows):
        cost = (inputs * rates["input"] + outputs * rates["output"]) / 1_000_000
    passed = sum(r["grade"] == "通过" for r in scored)
    return {
        "total": len(rows),
        "scored": len(scored),
        "passed": passed,
        "exact_match_rate": passed / len(scored) if scored else None,
        "unverified": sum(r["grade"] == "未核验" for r in rows),
        "incomplete": len(rows) - len(times),
        "p50_ms": median(times) if times else None,
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "unmetered_calls": missing,
        "measured_llm_estimate_cny": cost,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-paper", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.live_paper:
        paper = json.loads(args.live_paper.read_text(encoding="utf-8-sig"))
        token = os.environ["VIDEOMIND_EVAL_TOKEN"]
        with httpx.Client(
            base_url=f"http://127.0.0.1:{args.port}",
            timeout=90,
            trust_env=False,
            headers={"Authorization": "Bearer " + token},
        ) as client:
            rows = run_cases(client, paper)
        report = {
            "mode": "live",
            "rates": paper.get("rates"),
            "summary": summary(rows, paper.get("rates")),
            "rows": rows,
        }
    else:
        from evaluation.smoke import simulate

        report = simulate()
    out = Path("outputs/e2e") / uuid4().hex
    out.mkdir(parents=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report["mode"], report["summary"], out / "report.json")
    if any(r["grade"] not in ("通过", "未核验") for r in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
