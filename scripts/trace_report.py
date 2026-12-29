"""按一个追踪编号查看应用事件，支持本地日志文件或 Docker Compose。"""

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


def select(lines, identifier):
    rows = []
    for line in lines:
        if identifier not in line:
            continue
        try:
            r = json.loads(line[line.index("{") :])
            if (
                not isinstance(r, dict)
                or r.get("trace_id") != identifier
                or "elapsed_ms" not in r
            ):
                continue
            start = (
                datetime.fromisoformat(r["time"]).timestamp() - r["elapsed_ms"] / 1000
            )
        except (ValueError, KeyError, TypeError):
            continue
        rows.append((start, r))
    return sorted(rows, key=lambda pair: pair[0])


def render(rows):
    calls = Counter()
    totals = Counter()
    unknown = 0
    start = rows[0][0]
    output = ["起点(ms)  耗时(ms)  服务     事件 / 阶段  状态  详情"]
    for when, r in rows:
        kind = r["event"]
        calls[kind] += 1
        stage = r.get("stage") or r.get("role") or r.get("name") or r.get("route", "")
        details = [str(r[k]) for k in ("http_status", "outcome", "error") if k in r]
        if kind in ("model", "vision"):
            if "input_tokens" in r and "output_tokens" in r:
                totals[kind] += r["input_tokens"] + r["output_tokens"]
                details.append(f"{r['input_tokens']}+{r['output_tokens']} tokens")
            else:
                unknown += 1
        if "queue_ms" in r:
            details.append(f"排队 {r['queue_ms']}ms")
        output.append(
            f"{max(0, when - start) * 1000:8.0f} {r['elapsed_ms']:9.1f}  {r['service']:8} {kind} {stage}  {r['status']}  {' '.join(details)}"
        )
    output.append(
        f"主模型 {calls['model']} 次 / {totals['model']} tokens，视觉 {calls['vision']} 次 / {totals['vision']} tokens，未上报用量 {unknown} 次，ASR {calls['asr']} 次，工具 {calls['tool']} 次。"
    )
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_id", type=str.lower)
    parser.add_argument(
        "--file", type=Path, help="读取 UTF-8 JSON 行日志，- 表示标准输入"
    )
    parser.add_argument("--since", default="24h")
    parser.add_argument("--project", default="videomind-stack")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{32}", args.trace_id) or not int(args.trace_id, 16):
        parser.error("追踪编号应为非零 32 位十六进制字符串")
    if args.file == Path("-"):
        rows = select(sys.stdin, args.trace_id)
    elif args.file:
        with args.file.open(encoding="utf-8-sig") as stream:
            rows = select(stream, args.trace_id)
    else:
        cmd = [
            "docker",
            "compose",
            "-f",
            "compose.stack.yaml",
            "-p",
            args.project,
            "logs",
            "--no-log-prefix",
            "--no-color",
            "--since",
            args.since,
            "api",
            "worker",
        ]
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, encoding="utf8", errors="replace"
        ) as proc:
            rows = select(proc.stdout, args.trace_id)
            if proc.wait():
                raise SystemExit("无法读取 Compose 日志")
    if not rows:
        raise SystemExit("未找到记录，请检查追踪编号、时间范围、项目名与日志开关。")
    print(render(rows))


if __name__ == "__main__":
    main()
