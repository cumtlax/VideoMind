"""分离作答卷与带出处的审核卷。输出按内容分版，不覆盖人工修改。"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from videomind.utils import english
from videomind.video.media import stamp

TOOLS = {
    "fact": ["search_video", "get_video_content"],
    "paraphrase": ["search_video", "get_video_content"],
    "range": ["get_video_content"],
    "memory": ["search_video", "get_video_content"],
    "compare": ["search_video", "get_video_content"],
    "visual": ["get_frames"],
    "summary": ["create_output:summary"],
    "unanswerable": ["get_video_content"],
}


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def make_case(job, slot, kind, items):
    ids = list(dict.fromkeys(r["video_id"] for r in job.refs.values()))
    turns = []
    for item in items:
        sources = [{"id": k, **job.refs[k]} for k in item["ids"]]
        src = sources[0]
        question = item["question"]
        if re.search(r"\d{2}[SF]\d{2,}|search_video|get_video_content|create_output|get_frames", question):
            raise ValueError(f"{job.name}/{slot} 问题包含工具或证据编号")
        start = stamp(src["start_ms"] / 1000)
        if kind in ("range", "unanswerable"):
            end = stamp(src["end_ms"] / 1000)
            question = (
                f"Based only on the video from {start} to {end}, {question}"
                if english(question)
                else f"仅根据 {start} 至 {end} 的视频资料回答，{question}"
            )
        elif kind == "visual":
            question = f"请查看 {start} 的画面，{question}"
            src["file"] = f"frames/{src['id']}.jpg"
        negative = kind == "unanswerable"
        refusal = "Not stated in this interval." if english(question) else "该时间段没有足够信息，无法确认。"
        turns.append(
            {
                "question": question,
                "reference_answer": refusal if negative else item["answer"],
                "required_points": [] if negative else item["points"],
                "answerable": not negative,
                "evidence": [] if negative else sources,
                "scope_only": sources if negative else [],
            }
        )
    group = digest([ids, slot])
    return {
        "id": digest([ids, slot, kind]),
        "group_id": group,
        "batch": job.name,
        "slot": slot,
        "category": kind,
        "video_ids": ids,
        "review_status": "pending",
        "accepted_tools": TOOLS[kind],
        "turns": turns,
    }


def cases_from(tasks, results):
    cases = []
    questions = set()
    for job, data in zip(tasks, results, strict=True):
        for slot, kind in job.slots.items():
            items = data[slot]
            variants = [("fact", items[:1]), ("paraphrase", items[1:])] if kind == "pair" else [(kind, items)]
            for label, turns in variants:
                case = make_case(job, slot, label, turns)
                key = (*case["video_ids"], re.sub(r"[\W_]+", "", case["turns"][0]["question"].casefold()))
                if key in questions:
                    raise ValueError(f"{job.name}/{slot} 出现重复题目")
                questions.add(key)
                cases.append(case)
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("题号冲突")
    return cases


def exam(case):
    # 正向白名单，答案、评分点、时间证据和调用建议不提供给 Agent。
    return {
        "id": case["id"],
        "video_ids": case["video_ids"],
        "questions": [t["question"] for t in case["turns"]],
    }


def export(root, videos, model, tasks, results, edits=None):
    edits = edits or {}
    if set(edits) - {j.name for j in tasks}:
        raise ValueError("修订包含未知批次")
    revised = []
    for job, original in zip(tasks, results, strict=True):
        updates = edits.get(job.name, {})
        data = job.validate(json.dumps({**original, **updates}, ensure_ascii=False))
        revised.append(data)
    cases = cases_from(tasks, revised)
    assets = {
        k: {
            "path": v.path.relative_to(root).as_posix(),
            "duration_ms": v.duration_ms,
            "origin": v.origin,
            "evidence_hash": digest(v.evidence),
        }
        for k, v in videos.items()
    }
    coverage = {
        j.name: {"provided": len(j.visible()), "total": len(j.refs)}
        for j in tasks
        if "summary" in j.slots.values()
    }
    metadata = {
        "schema": 1,
        "summary_sources": coverage,
        "edited_slots": {k: list(v) for k, v in edits.items()},
        "model": model,
        "videos": assets,
        "cases": len(cases),
        "turns": sum(len(c["turns"]) for c in cases),
        "by_video": dict(Counter(c["video_ids"][0] for c in cases)),
        "by_category": dict(Counter(c["category"] for c in cases)),
    }
    parent = root / "evaluation" / "candidates"
    parent.mkdir(exist_ok=True, parents=True)
    target = parent / digest([metadata, cases])
    if target.exists():
        return target
    lines = [
        "# VideoMind 候选试题",
        "",
        *(f"- {k}　{v.path.parent.parent.name}" for k, v in videos.items()),
        "",
        *(
            f"- {name} 概括题依据全片均匀抽样的 {row['provided']}/{row['total']} 条字幕，重点核对是否遗漏主题。"
            for name, row in coverage.items()
            if row["provided"] < row["total"]
        ),
        "",
        f"共 {len(cases)} 个用例，{sum(len(c['turns']) for c in cases)} 轮问答，全部待人工审核。",
        "",
        "以下内容用于审核，禁止传给被测 Agent。拒答题的时间段只限定提问范围。多轮按顺序提问，跨视频按所列顺序载入。",
        "",
    ]
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "frames").mkdir(parents=True)
        for job in tasks:
            if job.image:
                (stage / "frames" / (next(iter(job.refs)) + ".jpg")).write_bytes(job.image)
        for file, rows in [("paper.jsonl", map(exam, cases)), ("review.jsonl", cases)]:
            (stage / file).write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
            )
        (stage / "manifest.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8"
        )
        paper = ["# VideoMind 作答卷", "", "各题单独建会话。按题号旁的视频顺序载入，多轮问题逐个提问。", ""]
        for i, c in enumerate(cases, 1):
            paper.append(f"## 第 {i:03} 题 · 视频 {' + '.join(c['video_ids'])}\n")
            for n, question in enumerate(exam(c)["questions"], 1):
                paper.extend([f"{n}. {question}", ""])
            lines.append(f"## {i:03} · {' + '.join(c['video_ids'])} · {c['category']} · {c['id']}\n")
            for turn in c["turns"]:
                lines.extend([turn["question"], "", f"参考回答　{turn['reference_answer']}", ""])
                if turn["required_points"]:
                    lines.extend(["核对要点　" + " · ".join(turn["required_points"]), ""])
                refs = turn["evidence"] or turn["scope_only"]
                for e in refs:
                    pos = stamp(e["start_ms"] / 1000)
                    if e["type"] == "FRAME":
                        lines.append(f"![{pos}]({e['file']})")
                    else:
                        lines.append(f"- {e['id']}　{pos} 至 {stamp(e['end_ms'] / 1000)}")
                lines.append("")
        (stage / "paper.md").write_text("\n".join(paper), encoding="utf8")
        (stage / "review.md").write_text("\n".join(lines), encoding="utf8")
        stage.rename(target)
    return target
