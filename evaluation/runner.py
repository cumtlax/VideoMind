"""逐题执行盲卷，保留实际返回、取证过程与耗时。"""

import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from filelock import FileLock
from videomind.config import load_environment
from videomind.runtime.telemetry import capture
from videomind.service import ChatService
from videomind.storage import cache
from videomind.storage.database import use_database
from videomind.video.media import stamp
from videomind.video.segments import atomic_write

from .sources import load_video
from .workspace import attach, isolated_database, prepare


def json_text(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def paper(directory):
    info = json.loads((directory / "manifest.json").read_text("utf8"))
    videos = info["videos"]
    rows = []
    seen = set()
    for n, line in enumerate((directory / "paper.jsonl").read_text("utf8").splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "video_ids", "questions"}:
            raise ValueError(f"第 {n} 题不是盲卷格式")
        key, ids, questions = row["id"], row["video_ids"], row["questions"]
        if (
            not isinstance(key, str)
            or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", key)
            or key in seen
            or not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) and re.fullmatch("[0-9]{2}", i) and i in videos for i in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(questions, list)
            or not questions
            or not all(isinstance(q, str) and q.strip() for q in questions)
        ):
            raise ValueError(f"第 {n} 题的题号、视频或问题无效")
        rows.append({"number": n, **row})
        seen.add(key)
    if not rows or len(rows) != info["cases"]:
        raise ValueError("题数和清单不一致")
    return rows, videos


def usage(events):
    calls = [r for r in events if r["kind"] in ("vision", "model")]
    known = [r for r in calls if all(type(r.get(k)) is int for k in ("input_tokens", "output_tokens"))]
    inputs = sum(r["input_tokens"] for r in known)
    outputs = sum(r["output_tokens"] for r in known)
    return {
        "model_calls": sum(r["kind"] == "model" for r in calls),
        "vision_calls": sum(r["kind"] == "vision" for r in calls),
        "unmetered_calls": len(calls) - len(known),
        "input_tokens": inputs,
        "output_tokens": outputs,
        "total_tokens": inputs + outputs,
    }


def stage_costs(events):
    """按用途累计服务耗时。并行调用可重叠，不代表用户端的等待时间。"""
    buckets = {}
    for event in events:
        if event["kind"] != "model":
            continue
        buckets.setdefault(event.get("stage") or "unknown", []).append(event)
    return {
        stage: {
            **usage(group),
            "elapsed_ms": round(sum(e.get("elapsed_ms", 0) for e in group), 2),
            "errors": sum(e.get("status") == "error" for e in group),
            "fast_calls": sum(bool(e.get("fast")) for e in group),
            "reasoning_tokens": sum(e.get("reasoning_tokens") or 0 for e in group),
            "cached_tokens": sum(e.get("cached_tokens") or 0 for e in group),
        }
        for stage, group in buckets.items()
    }


def ask(chat, question):
    reply = None
    error = None
    with capture() as events:
        start = perf_counter()
        try:
            reply = chat.ask(question)
        except Exception as exc:  # noqa: BLE001 - 独立记录单题失败，不保存凭证或服务端原始报错
            error = type(exc).__name__
        elapsed = round((perf_counter() - start) * 1000, 2)
    answer = reply.text if reply else None
    evidence = reply.evidence if reply else []
    status = "error" if reply is None else ("pending" if reply.wait_status else "returned")
    if status != "returned":
        outcome = status
    elif evidence:
        outcome = "cited"
    elif answer in ("当前证据不足，无法确认。", "Insufficient evidence to confirm."):
        outcome = "abstained"
    elif answer.startswith(("本轮未取得可核实", "总结未完成", "暂无可用字幕")):
        outcome = "unverified"
    else:
        outcome = "uncited"
    return {
        "question": question,
        "outcome": outcome,
        "answer": answer,
        "status": status,
        "error": error,
        "elapsed_ms": elapsed,
        "usage": usage(events),
        "evidence": evidence,
        "tools": [e for e in events if e["kind"] == "tool"],
        "retrievals": [e for e in events if e["kind"] == "retrieval"],
        "model_calls": [e for e in events if e["kind"] in ("model", "vision")],
    }


def solve(row, chat):
    turns = []
    for q in row["questions"]:
        turn = ask(chat, q)
        turns.append(turn)
        if turn["status"] != "returned":
            break
    return {
        "id": row["id"],
        "number": row["number"],
        "video_ids": row["video_ids"],
        "status": turns[-1]["status"],
        "elapsed_ms": round(sum(t["elapsed_ms"] for t in turns), 2),
        "usage": usage([e for turn in turns for e in turn["model_calls"]]),
        "turns": turns,
    }


@contextmanager
def scratch():
    old = cache.ROOT
    with TemporaryDirectory(prefix="vm-answers-") as folder:
        try:
            cache.ROOT = Path(folder)
            yield
        finally:
            cache.ROOT = old


def run_batch(rows, assets, root, folder, workers, vision):
    videos = {}
    for key in sorted({k for r in rows for k in r["video_ids"]}):
        v = load_video(root, key)
        signature = sha256(
            json.dumps(v.evidence, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:16]
        if (
            signature != assets[key]["evidence_hash"]
            or v.duration_ms != assets[key]["duration_ms"]
            or v.path.relative_to(root).as_posix() != assets[key]["path"]
        ):
            raise ValueError(f"{key} 素材与出题清单不同，请核对题库")
        videos[key] = v
    with isolated_database() as dsn:
        ready = prepare(videos)

        def run(row):
            dest = folder / "cases" / f"{row['number']:04}-{row['id']}.json"
            with use_database(dsn):
                result = {"id": row["id"], "number": row["number"], "video_ids": row["video_ids"]}
                try:
                    chat = ChatService.open("evaluation", "exam-" + uuid4().hex, vision=vision)
                    for key in row["video_ids"]:
                        attach(chat, videos[key], ready[key])
                    result.update(solve(row, chat))
                    result["video_map"] = {str(ready[k].id): k for k in row["video_ids"]}
                except Exception as exc:  # noqa: BLE001 - 保留失败题号，允许按题续跑
                    result.update(
                        status="error", error=type(exc).__name__, turns=[], usage=usage([]), elapsed_ms=0
                    )
                atomic_write(dest, json_text(result))
                print(
                    row["number"],
                    result["status"],
                    result.get("error", ""),
                    result["elapsed_ms"],
                    "ms",
                    result["usage"]["total_tokens"],
                    "tokens",
                    flush=True,
                )

        with scratch(), ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(run, rows))


def latency(rows):
    times = sorted(r["elapsed_ms"] for r in rows if r["status"] == "returned")
    if not times:
        return {}
    return {f"p{p}_ms": times[ceil(p * len(times) / 100) - 1] for p in (50, 95)}


def write_reports(folder):
    cases = [json.loads(p.read_text("utf8")) for p in sorted((folder / "cases").glob("*.json"))]
    atomic_write(folder / "answers.jsonl", "".join(json_text(c) + "\n" for c in cases))
    turns = [t for c in cases for t in c["turns"]]
    summary = {
        "cases": len(cases),
        "turns": len(turns),
        "statuses": dict(Counter(c["status"] for c in cases)),
        "outcomes": dict(Counter(t["outcome"] for t in turns)),
        "tool_calls": dict(Counter(e["name"] for t in turns for e in t["tools"])),
        "retrievals": sum(len(t["retrievals"]) for t in turns),
        "usage": usage([e for t in turns for e in t["model_calls"]]),
        "by_model_stage": stage_costs(e for t in turns for e in t["model_calls"]),
        "latency_per_turn": latency(turns),
        "latency_per_case": latency(cases),
        "sum_elapsed_ms": round(sum(c["elapsed_ms"] for c in cases), 2),
        "tool_errors": sum(e["status"] == "error" for t in turns for e in t["tools"]),
        "by_provider_role": {
            key: usage([e for t in turns for e in t["model_calls"] if e["kind"] == key])
            for key in ("model", "vision")
        },
    }
    atomic_write(folder / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# VideoMind 自动答题记录",
        "",
        f"共 {len(cases)} 题，执行 {len(turns)} 轮。返回结果包括拒答和证据不足提示，尚未评分。耗时从发问到回答保存，不含建索引。",
        "",
    ]
    titles = {
        "cited": "有证据引用",
        "abstained": "明确拒答",
        "unverified": "未通过核验",
        "uncited": "未附引用",
        "error": "执行异常",
        "pending": "未完成",
    }
    stats = summary["usage"]
    lines.extend(
        [
            " · ".join(f"{titles[k]} {n} 轮" for k, n in sorted(summary["outcomes"].items())),
            "",
            f"主模型 {stats['model_calls']} 次，视觉接口 {stats['vision_calls']} 次。已计量输入 {stats['input_tokens']:,}，输出 {stats['output_tokens']:,}，合计 {stats['total_tokens']:,} Token。未计量 {stats['unmetered_calls']} 次。",
            "",
        ]
    )
    if summary["by_model_stage"]:
        lines.extend(
            [
                "## 主模型调用审计",
                "",
                "耗时为各次调用的累计时间，并行部分有重叠。推理和缓存命中只统计服务已上报的数据，已包含在总用量中。",
                "",
                "|阶段|调用|失败|快速模式|输入|输出|推理|命中缓存|累计秒|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for stage, costs in summary["by_model_stage"].items():
            lines.append(
                f"|{stage}|{costs['model_calls']}|{costs['errors']}|{costs['fast_calls']}|"
                f"{costs['input_tokens']}|{costs['output_tokens']}|{costs['reasoning_tokens']}|"
                f"{costs['cached_tokens']}|{costs['elapsed_ms'] / 1000:.2f}|"
            )
        lines.append("")
    if summary["latency_per_turn"]:
        latency_stats = summary["latency_per_turn"]
        lines.extend(
            [
                f"单轮延迟 P50 为 {latency_stats['p50_ms'] / 1000:.2f} 秒，P95 为 {latency_stats['p95_ms'] / 1000:.2f} 秒。共 {sum(summary['tool_calls'].values())} 次工具执行，其中 {summary['tool_errors']} 次异常。",
                "",
            ]
        )
    for c in cases:
        file = f"cases/{c['number']:04}-{c['id']}.json"
        lines.extend(
            [f"## {c['number']:03} · 视频 {' + '.join(c['video_ids'])} · [执行明细]({file})", ""]
        )
        if c.get("error"):
            lines.extend(["准备失败　" + c["error"], ""])
        for t in c["turns"]:
            names = (
                " → ".join(e["name"] + ("（异常）" if e["status"] == "error" else "") for e in t["tools"])
                or "无"
            )
            counts = t["usage"]
            lines.extend(
                [
                    t["question"],
                    "",
                    t["answer"] or t["error"] or "未返回",
                    "",
                    f"{titles[t['outcome']]}　工具　{names}　检索 {len(t['retrievals'])} 次　引用 {len(t['evidence'])} 条",
                    "",
                    f"输入 {counts['input_tokens']:,} · 输出 {counts['output_tokens']:,} · 合计 {counts['total_tokens']:,} Token · {t['elapsed_ms'] / 1000:.2f} 秒",
                    "",
                ]
            )
            for item in t["retrievals"]:
                key = c["video_map"][item["video_id"]]
                times = "、".join(stamp(h["start_ms"] / 1000) for h in item["hits"][:3]) or "无匹配"
                lines.append(
                    f"- 视频 {key} · {item['query'] or '时间范围读取'} · 返回 {len(item['hits'])} 条 · 前三条起点 {times}"
                )
            if t["retrievals"]:
                lines.append("")
    atomic_write(folder / "answers.md", "\n".join(lines))
    return summary


def unfinished(folder, rows):
    """按题号、原问题和轮次核对进度。中断的多轮题从第一问重跑。"""
    expected = {f"{r['number']:04}-{r['id']}.json": r for r in rows}
    done = set()
    for file in (folder / "cases").glob("*.json"):
        row = expected.get(file.name)
        if row is None:
            raise ValueError("结果目录包含本试卷以外的题目")
        saved = json.loads(file.read_text("utf8"))
        if saved.get("id") != row["id"] or saved.get("video_ids") != row["video_ids"]:
            raise ValueError("已保存题目与当前试卷不一致")
        if (
            saved.get("status") == "returned"
            and [t["question"] for t in saved["turns"]] == row["questions"]
            and all(t["status"] == "returned" for t in saved["turns"])
        ):
            done.add(row["id"])
    return [r for r in rows if r["id"] not in done]


def main():
    load_environment()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path(os.getenv("VIDEOMIND_DATA_DIR") or "E:/VIDEOMIND_DATA")
    )
    p.add_argument("--dataset", required=True)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    p.add_argument("--numbers", nargs="+", type=int)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    directory = root / "evaluation" / "candidates" / args.dataset
    rows, assets = paper(directory)
    if args.numbers:
        if not set(args.numbers) <= {c["number"] for c in rows}:
            p.error("题号超出试卷范围")
        rows = [r for r in rows if r["number"] in args.numbers]
    config = {
        "dataset": directory.name,
        "paper": sha256(json_text([rows, assets]).encode()).hexdigest(),
        "vision": args.vision,
        "model": os.getenv("MODEL"),
        "numbers": [r["number"] for r in rows],
    }
    folder = args.resume or root / "evaluation" / "runs" / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:6]
    )
    print(folder, flush=True)
    if args.resume and not (folder / "run.json").is_file():
        p.error("续跑目录缺少 run.json")
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / ".run.lock"), timeout=0):
        if args.resume:
            if json.loads((folder / "run.json").read_text("utf8")) != config:
                p.error("续跑试卷、选题或模型配置不一致")
        else:
            atomic_write(folder / "run.json", json.dumps(config, ensure_ascii=False, indent=2))
        pending = unfinished(folder, rows)
        if pending:
            run_batch(pending, assets, root, folder, args.workers, args.vision)
        summary = write_reports(folder)
        print(json_text(summary))
        if summary["statuses"].get("returned", 0) != len(rows):
            raise SystemExit("有未完成题目，使用 --resume 指定本次目录重试")


if __name__ == "__main__":
    main()
