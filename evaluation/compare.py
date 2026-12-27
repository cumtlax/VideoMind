"""比较两次相同试卷的自动答题与阅卷结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from videomind.video.segments import atomic_write


def read_run(path: Path):
    if (path / "metrics.json").is_file():
        folder, grading = path.parent, path
    else:
        folder = path
        choices = list(folder.glob("grading-*/metrics.json"))
        if len(choices) != 1:
            raise ValueError(f"{path} 有 {len(choices)} 份评分，请指定具体的 grading-* 目录")
        grading = choices[0].parent
    meta = json.loads((folder / "run.json").read_text("utf8"))
    metrics = json.loads((grading / "metrics.json").read_text("utf8"))
    summary = json.loads((folder / "summary.json").read_text("utf8"))
    if metrics["dataset"] != meta["dataset"] or metrics["cases"] != len(meta["numbers"]):
        raise ValueError("评分与答题目录不一致")
    return folder, grading, meta, metrics, summary


def compare(before: Path, after: Path) -> Path:
    before, old_grade, old_meta, old, old_run = read_run(before)
    after, new_grade, new_meta, new, new_run = read_run(after)
    if old_meta["paper"] != new_meta["paper"] or old_meta["numbers"] != new_meta["numbers"]:
        raise ValueError("试卷指纹或选题不一致")
    if old["judge_model"] != new["judge_model"]:
        raise ValueError("裁判模型不一致")
    rows = [
        ("平均分", old["mean_score"], new["mean_score"], "分"),
        ("严格通过率", old["passed"]["pct"], new["passed"]["pct"], "%"),
        ("核心答案正确率", old["correct"]["pct"], new["correct"]["pct"], "%"),
        ("可答题正确率", old["correct_positive"]["pct"], new["correct_positive"]["pct"], "%"),
        ("正确拒答率", old["correct_refusal"]["pct"], new["correct_refusal"]["pct"], "%"),
        ("多轮承接率", old["context"]["pct"], new["context"]["pct"], "%"),
        ("引用命中率", old["target_overlap"]["pct"], new["target_overlap"]["pct"], "%"),
        ("无依据断言率", old["unsupported"]["pct"], new["unsupported"]["pct"], "%"),
        ("未核验轮次", old["no_result"], new["no_result"], "轮"),
        ("总 Token", old_run["usage"]["total_tokens"], new_run["usage"]["total_tokens"], "tokens"),
        ("主模型调用", old_run["usage"]["model_calls"], new_run["usage"]["model_calls"], "次"),
        ("视觉调用", old_run["usage"]["vision_calls"], new_run["usage"]["vision_calls"], "次"),
        ("单轮 P95", old_run["latency_per_turn"]["p95_ms"], new_run["latency_per_turn"]["p95_ms"], "ms"),
    ]
    lines = [
        "# VideoMind 自动阅卷前后对比",
        "",
        f"优化前　`{before.name}/{old_grade.name}`",
        f"优化后　`{after.name}/{new_grade.name}`",
        "",
        "| 指标 | 优化前 | 优化后 | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for name, previous, current, unit in rows:
        left = "无样本" if previous is None else f"{previous:,}{unit}"
        right = "无样本" if current is None else f"{current:,}{unit}"
        change = "—"
        if previous is not None and current is not None:
            delta = current - previous
            change = (
                f"{delta:+.2f} 个百分点"
                if unit == "%"
                else f"{delta:+,.2f}{unit}"
                if unit in {"ms", "分"}
                else f"{delta:+,}{unit}"
            )
        lines.append(f"| {name} | {left} | {right} | {change} |")

    lines.extend(
        [
            "",
            "结果仅反映同卷开发回归。裁判评分和参考答案仍需要人工抽查。",
        ]
    )
    target = after / "comparison.md"
    atomic_write(target, "\n".join(lines) + "\n")
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.before.resolve(), args.after.resolve()))


if __name__ == "__main__":
    main()
