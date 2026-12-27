"""生成按题型、按视频和按轮次可回查的阅卷报告。"""

import json
from collections import Counter
from statistics import mean

from videomind.video.segments import atomic_write

from .export import digest

TITLES = {
    "fact": "事实问答",
    "paraphrase": "语义改写",
    "unanswerable": "限定区间拒答",
    "memory": "多轮追问",
    "summary": "全片概括",
    "range": "时间定位",
    "compare": "跨视频比较",
    "visual": "画面理解",
}


def rate(flags):
    values = list(flags)
    return {
        "hits": sum(values),
        "n": len(values),
        "pct": round(100 * sum(values) / len(values), 2) if values else None,
    }


def ratio(r):
    return f"{r['hits']}/{r['n']}（{r['pct']:.1f}%）" if r["n"] else "无样本"


def group(rows):
    return {"mean_score": round(mean(r["score"] for r in rows), 2), "passed": rate(r["passed"] for r in rows)}


def stats(cases):
    ts = [t for c in cases for t in c["turns"]]
    real = [t for t in ts if t["substantive"] and t["answerable"]]
    searches = [r for t in ts for r in t["ranks"]]
    retrieval = {}
    for stage in ("BM25", "pgvector", "RRF", "重排序"):
        nums = [r["ranks"][stage] for r in searches]
        retrieval[stage] = {
            "hit5": rate(n is not None for n in nums),
            "mrr5": round(mean(1 / n if n else 0 for n in nums), 4) if nums else None,
        }
    return {
        **group(cases),
        "cases": len(cases),
        "turns": len(ts),
        "by_category": {
            k: group([c for c in cases if c["category"] == k])
            for k in TITLES
            if any(c["category"] == k for c in cases)
        },
        "by_video": {
            k: group([c for c in cases if c["video_ids"][0] == k])
            for k in sorted({c["video_ids"][0] for c in cases})
        },
        "correct": rate(t["correct"] for t in ts),
        "correct_positive": rate(t["correct"] for t in ts if t["answerable"]),
        "correct_refusal": rate(t["correct"] for t in ts if not t["answerable"]),
        "context": rate(
            t["judge"]["context_ok"] is True and t["substantive"]
            for c in cases
            if c["category"] == "memory"
            for t in c["turns"][1:]
        ),
        "tool_selected": rate(t["tool_selected"] for t in ts),
        "tool_ok": rate(t["tool_ok"] for t in ts),
        "target_overlap": rate(t["target_overlap"] for t in ts if t["target_overlap"] is not None),
        "grounded": rate(
            t["judge"]["grounding"] == 2 and t["citations_ok"] and not t["judge"]["unsupported"] for t in real
        ),
        "unsupported": rate(t["judge"]["unsupported"] for t in real),
        "no_result": sum(t["outcome"] == "unverified" for t in ts),
        "retrieval": retrieval,
        "turns_with_search": sum(bool(t["ranks"]) for t in ts),
        "audit_cases": sum(any("audit" in t["judge"] for t in c["turns"]) for c in cases),
        "review_list": [c["number"] for c in cases if c["flagged"]],
        "scores": dict(Counter(str(c["score"]) for c in cases)),
        "failed_cases": [c["number"] for c in cases if not c["passed"]],
        "with_verification_failure": [
            c["number"] for c in cases if any(t["outcome"] == "unverified" for t in c["turns"])
        ],
        "positive_refusals": [
            c["number"] for c in cases if any(t["answerable"] and t["refusal"] for t in c["turns"])
        ],
        "unsupported_cases": [
            c["number"]
            for c in cases
            if any(t["answerable"] and t["substantive"] and t["judge"]["unsupported"] for t in c["turns"])
        ],
        "has_intermediate_grade": any(
            t["judge"][k] == 1 for t in ts for k in ("correctness", "coverage", "grounding")
        ),
        "mean_ms_by_outcome": {
            out: round(mean(t["elapsed_ms"] for t in ts if t["outcome"] == out), 2)
            for out in sorted({t["outcome"] for t in ts})
        },
    }


def explanation(t):
    if t["outcome"] == "unverified":
        return "系统未交付已核验答案，本轮零分。该提示不计为正确拒答或编造。"
    if t["outcome"] == "abstained" and t["answerable"]:
        return "可答题被明确拒答，本轮零分。"
    return t["judge"]["reason"]


def markdown(s, cases, execution):
    lines = [
        "# VideoMind 自动阅卷报告",
        "",
        f"本次使用 {s['dataset']} 候选卷，{s['cases']} 题共 {s['turns']} 轮。被测模型为 {s['model']}，裁判为 {s['judge_model']}。",
        "",
        f"**平均 {s['mean_score']:.2f} 分，严格通过 {ratio(s['passed'])}。** 每题满分 100 分，追问与首问等权。各轮全部通过才算该题通过。",
        "",
        f"当前题目用于开发回归。参考答案未全部经过人工确认，出题模型为 {s['source_model']}，请留意同源模型的评分偏差。{s['audit_cases']} 题做了隐藏考生回答的二次题源核查。复查标记不自动剔除题目。",
        "",
        "[逐题评分与原因](details.md) · [评分数据](scores.jsonl) · [指标明细](metrics.json) · [原答卷](../answers.md)",
        "",
        "## 优先排查",
        "",
        f"- {len(s['failed_cases'])} 道未通过题中有 {len(s['with_verification_failure'])} 道至少一轮未交付核验结果。可先从执行明细区分工具异常、检索遗漏与核验失败。",
        "- 可答题拒答涉及的题号为 "
        + ("、".join(map(str, s["positive_refusals"])) or "无")
        + "。应核对证据是否在候选片段或原帧中。",
        "- 有实质回答但被判存在无依据断言的题号为 "
        + ("、".join(map(str, s["unsupported_cases"])) or "无")
        + "。建议由人工核对引文与人物归属。",
        "- 本次语义裁判没有使用中间档，可能低估部分正确和要点遗漏，建议对高分题也抽样复核。"
        if not s["has_intermediate_grade"]
        else "- 建议抽查裁判判为部分正确的题目。",
        "",
        "## 各题型表现",
        "",
        "| 题型 | 平均分 | 严格通过 |",
        "|---|---:|---:|",
    ]
    for k, g in s["by_category"].items():
        lines.append(f"| {TITLES[k]} | {g['mean_score']:.2f} | {ratio(g['passed'])} |")
    lines += ["", "## 能力诊断", "", "| 指标 | 结果 | 口径 |", "|---|---:|---|"]
    for key, title, scope in [
        ("correct", "核心答案正确", "按轮，含正确拒答，排除无依据断言"),
        ("correct_positive", "可答题答对", "仅可答轮次"),
        ("correct_refusal", "正确拒答", "仅限定区间无答案题，允许解释缺失原因"),
        ("context", "追问承接", "仅多轮的后续问题，须有效回答并正确理解指代"),
        ("tool_selected", "预期工具选择命中", "本轮至少尝试一种可接受工具，允许多条路径"),
        ("tool_ok", "工具取证满足范围", "可接受工具成功返回目标视频资料，时间与视觉题要求覆盖目标位置"),
        ("target_overlap", "引用命中参考位置", "所有可答轮次，跨视频逐个命中。其他等价证据可能不重叠"),
        ("grounded", "充分有据", "仅可答题实质回答，引用完整且裁判认为有充分支持"),
        ("unsupported", "疑似无依据断言", "同上，按轮计，不能视为人工确认的幻觉率"),
    ]:
        lines.append(f"| {title} | {ratio(s[key])} | {scope} |")
    lines += [
        "",
        f"未交付已核验答案的系统提示共 {s['no_result']} 轮。没有证据、证据冲突和回答错误需要结合明细区分。",
        "",
        "## 首次检索",
        "",
        "每轮每个目标视频只取第一次带查询词的检索。排除无答案题、概括、视觉题以及仅按时间读取的轮次。前五候选任一与对应标注区间交叠即为命中。MRR@5 为首条命中名次倒数的平均，未命中记零。这里衡量实际查询，不能代表所有问题。",
        "",
        f"共 {s['turns_with_search']} 轮产生可比较的检索。",
        "",
        "| 阶段 | Hit@5 | MRR@5 |",
        "|---|---:|---:|",
    ]
    for k, r in s["retrieval"].items():
        lines.append(f"| {k} | {ratio(r['hit5'])} | {r['mrr5'] if r['mrr5'] is not None else '无样本'} |")
    lines += [
        "",
        "## 按视频统计",
        "",
        "跨视频题归到第一段视频。",
        "",
        "| 视频 | 平均分 | 严格通过 |",
        "|---|---:|---:|",
    ]
    for k, g in s["by_video"].items():
        lines.append(f"| {k} · {s['titles'][k]} | {g['mean_score']:.2f} | {ratio(g['passed'])} |")
    lines += ["", "## 未通过题目", "", "| 题号 | 类型 | 题分 | 未通过轮次和原因 |", "|---|---|---:|---|"]
    for c in cases:
        if c["passed"]:
            continue
        reason = "；".join(
            f"第{i}轮 {explanation(t)}" for i, t in enumerate(c["turns"], 1) if not t["passed"]
        )
        lines.append(
            f"| {c['number']} | {TITLES[c['category']]} | {c['score']:.1f} | "
            + reason.replace("|", "/").replace("\n", " ")
            + " |"
        )
    lines += ["", "## 复查清单", "", "首轮裁判标记、二次核查或时间窗不一致均进入清单，不能直接认定题库有误。"]
    for c in cases:
        if not c["flagged"]:
            continue
        alerts = []
        for t in c["turns"]:
            if t["judge"].get("audit"):
                alerts.append(t["judge"]["audit"])
            if t["correct"] and t["target_overlap"] is False:
                alerts.append("语义通过但实际引用与标注时间未重叠，请核对等价证据。")
        lines.append(f"- 第 {c['number']} 题　" + (" ".join(alerts) or "首轮提出疑点，二次核查未确认。"))
    cost = s["judge_usage"]
    lines += [
        "",
        "## 评分与用量",
        "",
        "裁判独立检查正确性、完整性、依据，各按 0、1、2 档折算为 40、20、20 分。Python 检查工具取证和证据范围，各占 10 分。可答题须有相应引用才给依据分，视觉题接受目标前后 1 秒的帧或 OCR。无答案题如说明了缺失信息且三项语义均为满分，即使回复不是固定拒答句也按正确拒答计。无引用的正确拒答可通过范围读取获得证据分。无依据断言的依据分最多 10 分。",
        "",
        "系统失败、可答题拒答、无答案题未正确拒答整轮计零。严格通过还要求三个语义项满分、两项规则通过、没有无依据断言，且追问承接正确。原始裁判输出和规则结果均保留。",
        "",
        f"裁判用量含缓存记录对应的初次调用及题源核查，共 {cost['calls']} 次，输入 {cost['input_tokens']:,}、输出 {cost['output_tokens']:,} Token，缺失用量 {cost['unmetered_calls']} 次。离线重新汇总不会再次消耗模型额度。",
    ]
    if execution:
        lines += [
            "",
            f"答题阶段主模型与视觉模型合计 {execution['usage']['total_tokens']:,} Token。单轮 P50 为 {execution['latency_per_turn']['p50_ms'] / 1000:.2f} 秒，P95 为 {execution['latency_per_turn']['p95_ms'] / 1000:.2f} 秒。",
        ]
    return "\n".join(lines) + "\n"


def write_report(folder, model, config, cases, costs):
    manifest = folder.parent.parent / "candidates" / config["dataset"] / "manifest.json"
    meta = json.loads(manifest.read_text("utf8"))
    s = stats(cases)
    s.update(
        dataset=config["dataset"],
        model=config["model"],
        judge_model=model,
        source_model=meta["model"],
        titles={k: v["path"].split("/")[0].split("_", 1)[-1] for k, v in meta["videos"].items()},
        judge_usage=dict(sum((Counter(r) for r in costs), Counter())),
    )
    for field in ("input_tokens", "output_tokens", "unmetered_calls", "calls"):
        s["judge_usage"].setdefault(field, 0)
    execution = (
        json.loads((folder / "summary.json").read_text("utf8"))
        if (folder / "summary.json").exists()
        else None
    )
    output = folder / ("grading-" + digest([s, cases]))
    output.mkdir(exist_ok=True)
    details = ["# VideoMind 逐题评分", ""]
    for c in cases:
        details += [
            f"## 第 {c['number']:03} 题 · {TITLES[c['category']]} · {c['score']:.1f} 分",
            "",
            f"[原始执行记录](../cases/{c['number']:04}-{c['id']}.json)",
            "",
        ]
        for t in c["turns"]:
            p = t["parts"]
            details += [
                t["question"],
                "",
                "实际回答　" + t["answer"],
                "",
                "候选参考　" + t["reference"],
                "",
                f"本轮 {t['score']} 分。正确性 {p['correctness']}/40，完整性 {p['coverage']}/20，依据 {p['grounding']}/20，工具 {p['tool']}/10，取证 {p['evidence']}/10。",
                "",
                explanation(t),
                "",
                "复核提示　" + t["judge"]["audit"] if t["judge"].get("audit") else "",
                f"工具选择 {'命中' if t['tool_selected'] else '未命中'}，取证范围 {'满足' if t['tool_ok'] else '未满足'}。",
                "",
                f"耗时 {t['elapsed_ms'] / 1000:.2f} 秒，{t['tokens']:,} Token。",
                "",
            ]
    atomic_write(output / "metrics.json", json.dumps(s, ensure_ascii=False, indent=2))
    atomic_write(output / "scores.jsonl", "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    atomic_write(output / "details.md", "\n".join(details))
    atomic_write(output / "report.md", markdown(s, cases, execution))
    return output
