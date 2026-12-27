"""按轮计算可复核的规则分，再将同一题内各轮等权合并。"""

from statistics import mean


def overlap(a, b):
    if a["video_id"] != b["video_id"]:
        return False
    if b["type"] == "FRAME":
        return a.get("type") in {"FRAME", "OCR"} and abs(a["start_ms"] - b["start_ms"]) <= 1000
    return a["start_ms"] < b["end_ms"] and b["start_ms"] < a["end_ms"]


def normalize(row, mapping):
    return {**row, "video_id": mapping[row["video_id"]]}


def label(tool):
    return (
        "create_output:" + str(tool["args"].get("type")) if tool["name"] == "create_output" else tool["name"]
    )


def retrieval_ranks(turn, mapping, targets):
    """每个目标视频的首次关键词或向量查询，不把后续重试的最佳成绩当首轮成绩。"""
    rows = []
    counted = set()
    for retrieval in turn["retrievals"]:
        key = mapping[retrieval["video_id"]]
        if not retrieval["query"] or key in counted or not any(t["video_id"] == key for t in targets):
            continue
        counted.add(key)
        ranks = {}
        for stage in ("BM25", "pgvector", "RRF", "重排序"):
            rank = None
            for pos, sid in enumerate(retrieval["ranks"].get(stage, [])[:5], 1):
                start, end = retrieval["candidate_windows"][sid]
                hit = {"video_id": key, "start_ms": start, "end_ms": end}
                if any(overlap(hit, t) for t in targets):
                    rank = pos
                    break
            ranks[stage] = rank
        rows.append({"video_id": key, "query": retrieval["query"], "ranks": ranks})
    return rows


def score_turn(case, ref, turn, gold, decision):
    mapping = case["video_map"]
    expected = ref["accepted_tools"]
    targets = gold["evidence"] or gold["scope_only"]
    category = ref["category"]
    accepted = [tool for tool in turn["tools"] if label(tool) in expected]
    successful = [tool for tool in accepted if tool["status"] == "ok"]
    evidence = [normalize(r, mapping) for r in turn["evidence"]]
    returned = [
        normalize(e, mapping)
        for tool in successful
        for field in ("refs", "summary_refs")
        for e in tool.get(field, {}).values()
    ]

    def covers(items):
        return all(any(e["video_id"] == video for e in items) for video in case["video_ids"])

    def targeted(items):
        return all(
            any(overlap(e, t) for e in items for t in targets if t["video_id"] == vid)
            for vid in case["video_ids"]
        )

    selected = bool(accepted)
    if category in {"visual", "range", "unanswerable"}:
        tool_ok = targeted(returned)
    else:
        tool_ok = covers(returned)
    answerable = gold["answerable"]
    verified = turn["outcome"] != "unverified" and bool(turn["answer"] and turn["answer"].strip())
    # 说明“材料没有交代”也可能是无答案题的完整回答。失败提示永不算正确拒答。
    refusal = verified and (
        decision["refusal"]
        or turn["outcome"] == "abstained"
        or (
            not answerable
            and decision["correctness"] == 2
            and decision["coverage"] == 2
            and decision["grounding"] == 2
            and not decision["unsupported"]
        )
    )
    abstain_ok = not answerable and refusal and not decision["unsupported"]
    citations_ok = covers(evidence) if answerable else abstain_ok and tool_ok
    if category in {"range", "visual"}:
        citations_ok = targeted(evidence)
    content_ok = verified and ((answerable and not refusal) or abstain_ok)
    parts = {
        "correctness": 20 * decision["correctness"],
        "coverage": 10 * decision["coverage"],
        "grounding": 10 * decision["grounding"],
        "tool": 10 * int(tool_ok),
        "evidence": 10 * int(citations_ok),
    }
    if not content_ok:
        parts = {k: 0 for k in parts}
    elif not citations_ok:
        parts["grounding"] = 0
    if decision["unsupported"]:
        parts["grounding"] = min(parts["grounding"], 10)
    full = content_ok and decision["correctness"] == 2 and not decision["unsupported"]
    passed = (
        full
        and decision["coverage"] == 2
        and decision["grounding"] == 2
        and citations_ok
        and tool_ok
        and decision["context_ok"] is not False
    )
    return {
        "question": turn["question"],
        "answer": turn["answer"],
        "reference": gold["reference_answer"],
        "answerable": answerable,
        "outcome": turn["outcome"],
        "judge": decision,
        "score": sum(parts.values()),
        "parts": parts,
        "passed": passed,
        "correct": full,
        "tool_selected": selected,
        "tool_ok": tool_ok,
        "citations_ok": citations_ok,
        "target_overlap": targeted(evidence) if answerable else None,
        "refusal": refusal,
        "substantive": verified and not refusal,
        "ranks": retrieval_ranks(turn, mapping, targets)
        if answerable and category not in ("visual", "summary")
        else [],
        "elapsed_ms": turn["elapsed_ms"],
        "tokens": turn["usage"]["total_tokens"],
    }


def grade_case(case, ref, verdicts):
    turns = [
        score_turn(case, ref, t, g, d) for t, g, d in zip(case["turns"], ref["turns"], verdicts, strict=True)
    ]
    return {
        "number": case["number"],
        "id": case["id"],
        "category": ref["category"],
        "video_ids": case["video_ids"],
        "score": mean(t["score"] for t in turns),
        "passed": all(t["passed"] for t in turns),
        "flagged": any(
            t["judge"]["reference_issue"]
            or t["judge"].get("audit")
            or (t["correct"] and t["target_overlap"] is False)
            for t in turns
        ),
        "turns": turns,
    }


def publish(folder, model, config, pairs, verdicts):
    from .report import write_report

    cases = [
        grade_case(case, ref, decisions) for (case, ref), (decisions, _) in zip(pairs, verdicts, strict=True)
    ]
    return write_report(folder, model, config, cases, [stats for _, stats in verdicts])
