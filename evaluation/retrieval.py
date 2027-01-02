"""用同一次召回的候选集对比排序策略。题目与标签只供离线评测使用。"""

import argparse
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean

from videomind.config import load_environment
from videomind.rag.embedding import IndexService, model_id
from videomind.rag.hybrid import search
from videomind.storage.models import SegmentDraft
from videomind.storage.repositories import (
    ConversationRepository,
    SegmentRepository,
    TaskRepository,
    UserRepository,
)
from videomind.video.media import read_srt

from evaluation.workspace import isolated_database


def metrics(ranking, relevant):
    """二元相关度，按不同片段计分，空标签只统计空召回。"""
    top = list(dict.fromkeys(ranking))[:5]
    if not relevant:
        return {"empty": int(not top)}
    ranks = [n for n, sid in enumerate(top, 1) if sid in relevant]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(relevant))))
    return {
        "Hit@1": int(1 in ranks),
        "Hit@5": int(bool(ranks)),
        "Recall@3": sum(i <= 3 for i in ranks) / len(relevant),
        "Recall@5": len(ranks) / len(relevant),
        "MRR@5": 1 / ranks[0] if ranks else 0,
        "nDCG@5": sum(1 / math.log2(i + 1) for i in ranks) / ideal,
    }


def blended(scores):
    totals = {}
    for channel in ("lexical", "semantic"):
        values = scores[channel]
        peak = max(values.values(), default=1)
        for sid, value in values.items():
            totals[sid] = totals.get(sid, 0) + value / peak
    return sorted(totals, key=totals.get, reverse=True)


def relevant_ids(rows, windows):
    hits = set()
    for start, end in windows:
        if not 0 <= start < end or not math.isfinite(end):
            raise ValueError("标签时间窗无效")
        matched = {
            sid
            for sid, _, a, b, _ in rows
            if a < round(end * 1000) and b > round(start * 1000)
        }
        if not matched:
            raise ValueError(f"标签未落入任何字幕 {start}–{end}，请核对题源")
        hits.update(matched)
    return hits


def evaluate(rows, item):
    scores = {}
    result = search(rows, item["query"], expand=False, scores=scores)
    if scores["indexed"] != len(rows):
        raise ValueError("向量缺失，不能用降级结果代替消融")
    ranking = {
        "BM25": result.ranks["BM25"],
        "pgvector": scores["raw"],
        "filtered": result.ranks["pgvector"],
        "blend": blended(scores),
        "RRF": result.ranks["RRF"],
        "rerank": result.ranks["重排序"],
    }
    relevant = relevant_ids(rows, item["windows"])
    positions = {sid: i for i, (sid, *_) in enumerate(rows, 1)}
    return {
        "query": item["query"],
        "windows": item["windows"],
        "relevant": sorted(positions[x] for x in relevant),
        "ranks": {k: [positions[x] for x in v[:5]] for k, v in ranking.items()},
        "metrics": {k: metrics(v, relevant) for k, v in ranking.items()},
    }


def summarize(results):
    if not results:
        raise ValueError("评测集为空")
    data = {}
    for record in results:
        for method, values in record["metrics"].items():
            for metric, value in values.items():
                data.setdefault(method, {}).setdefault(metric, []).append(value)
    return {
        k: {m: round(mean(v), 5) for m, v in values.items()}
        for k, values in data.items()
    }


def corpus(path):
    cues = read_srt(path)
    if not cues:
        raise ValueError(f"字幕为空 {path.name}")
    cid = ConversationRepository().create(UserRepository().get_or_create("retrieval"))
    video, task, _ = TaskRepository().register(
        cid, str(path), "LOCAL", path.stem, "evaluation"
    )
    records = [
        SegmentDraft("SUBTITLE", round(c.start * 1000), round(c.end * 1000), c.text)
        for c in cues
    ]
    repo = SegmentRepository()
    ids = repo.write_batch(video, task, records)
    TaskRepository().update(task, status="READY")
    if len(set(ids)) != len(ids):
        raise ValueError("存在重复字幕，请先去重")
    IndexService().index(ids, [c.text for c in cues])
    return [(sid, r.segment_type, r.start_ms, r.end_ms, r.content) for sid, r in zip(ids, records, strict=True)]


def breakdown(results):
    positives = sum(bool(q["windows"]) for q in results)
    return {
        "positive": positives,
        "negative": len(results) - positives,
        "summary": summarize(results),
    }


def markdown(report):
    lines = [
        "# RAG 检索消融",
        "",
        f"向量模型 `{report['model']}`",
        "",
        "标签与片段按时间重叠匹配。正例按查询取平均，负例单列空召回率。",
        "",
    ]
    for group, data in report["groups"].items():
        lines.extend(
            [
                f"## {group} · 正例 {data['positive']} · 负例 {data['negative']}",
                "",
                "|策略|Hit@1|Hit@5|Recall@3|Recall@5|MRR@5|nDCG@5|负例空召回率|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for strategy, values in data["summary"].items():
            cols = [
                "Hit@1",
                "Hit@5",
                "Recall@3",
                "Recall@5",
                "MRR@5",
                "nDCG@5",
                "empty",
            ]
            cells = [f"{values[m]:.4f}" if m in values else "—" for m in cols]
            lines.append("|" + "|".join([strategy, *cells]) + "|")
        lines.append("")
    lines.extend(["## 现行重排前五未命中的正例", ""])
    for name, data in report["sets"].items():
        for item in data["queries"]:
            if item["windows"] and not item["metrics"]["rerank"]["Hit@5"]:
                lines.append(f"- {name} · {item['query']} · 标注秒数 {item['windows']}")
    return "\n".join(lines) + "\n"


def run(manifest):
    report = {
        "model": model_id(),
        "sets": {},
    }
    all_results = []
    groups = {}
    for name, spec in json.loads(manifest.read_text(encoding="utf-8-sig")).items():
        path = manifest.parent / spec["srt"]
        labels = [
            t
            for f in spec["labels"]
            for t in json.loads((manifest.parent / f).read_text(encoding="utf-8-sig"))
        ]
        if any(not t["query"].strip() for t in labels) or len(
            {t["query"] for t in labels}
        ) != len(labels):
            raise ValueError(f"{name} 存在空查询或重复查询")
        rows = corpus(path)
        results = [evaluate(rows, t) for t in labels]
        all_results.extend(results)
        for record in results:
            query_lang = "zh" if re.search("[一-鿿]", record["query"]) else "en"
            group = query_lang + " → " + spec.get("language", "unknown")
            groups.setdefault(group, []).append(record)
        report["sets"][name] = {
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "segments": len(rows),
            "summary": summarize(results),
            "queries": results,
        }
        print(name, len(rows), len(results), flush=True)
    groups = {"总体": all_results, **groups}
    report["groups"] = {name: breakdown(items) for name, items in groups.items()}
    report["summary"] = report["groups"]["总体"]["summary"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json":
        parser.error("--out 需要 .json 文件名")
    load_environment()
    with isolated_database():
        result = run(args.manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    args.out.with_suffix(".md").write_text(markdown(result), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
