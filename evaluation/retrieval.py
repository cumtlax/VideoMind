"""用同一次召回的候选集对比排序策略。题目与标签只供离线评测使用。"""

import argparse
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean

from videomind.config import load_environment, model_from_env
from videomind.rag.embedding import model_id
from videomind.rag.hybrid import search
from videomind.rag.rewrite import rewriter
from videomind.runtime.model import MeteredModel, Usage
from videomind.runtime.telemetry import capture
from videomind.storage.repositories import (
    ConversationRepository,
    PartRepository,
    SegmentRepository,
    TaskRepository,
    UserRepository,
)
from videomind.video.media import read_srt
from videomind.workflow.index import IndexService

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
    for channel, weight in (("lexical", scores["lexical_weight"]), ("semantic", 1)):
        values = scores[channel]
        peak = max(values.values(), default=1)
        for sid, value in values.items():
            totals[sid] = totals.get(sid, 0) + weight * value / peak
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


def evaluate(rows, item, rewrite=None):
    scores = {}
    with capture() as events:
        result = search(
            rows, item["query"], expand=False, scores=scores, rewrite=rewrite
        )
    if scores["indexed"] != len(rows):
        raise ValueError("向量缺失，不能用降级结果代替消融")
    ranking = {
        "BM25": result.ranks["BM25"],
        "pgvector": scores["raw"],
        "filtered": result.ranks["pgvector"],
        "blend": blended(scores),
        "RRF": result.ranks["RRF"],
        "original": result.ranks.get("原查询", result.ranks["重排序"]),
        "fixed": scores.get("fixed", result.ranks["重排序"]),
        "cross_fusion": result.ranks.get("跨语言融合") or result.ranks["重排序"],
        "rerank": result.ranks["重排序"],
    }
    relevant = relevant_ids(rows, item["windows"])
    positions = {sid: i for i, (sid, *_) in enumerate(rows, 1)}
    return {
        "query": item["query"],
        "rewrite": scores.get("rewrite"),
        "calls": [e for e in events if e["kind"] == "model"],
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
    part = PartRepository().create(
        task, video, 0, 0, round(max(c.end for c in cues) * 1000), status="READY"
    )
    records = [
        (
            "SUBTITLE",
            round(c.start * 1000),
            round(c.end * 1000),
            c.text,
            None,
            None,
            False,
            None,
            {},
            None,
        )
        for c in cues
    ]
    repo = SegmentRepository()
    ids = repo.write_batch(video, part, records)
    if len(set(ids)) != len(ids):
        raise ValueError("存在重复字幕，请先去重")
    IndexService().index(ids, [c.text for c in cues])
    return [(sid, *record[:4]) for sid, record in zip(ids, records, strict=True)]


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
    if report.get("rewrite_model"):
        queries = [q for data in report["sets"].values() for q in data["queries"]]
        calls = [call for q in queries for call in q["calls"]]
        tokens = sum(
            c.get("input_tokens", 0) + c.get("output_tokens", 0) for c in calls
        )
        valid = sum(bool(q["rewrite"]) for q in queries)
        lines.extend(
            [
                f"改写模型 `{report['rewrite_model']}` · 调用 {len(calls)} 次 · 有效改写 {valid} 次 · 已上报 {tokens} tokens",
                "",
            ]
        )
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


def run(manifest, model=None):
    report = {
        "model": model_id(),
        "rewrite_model": getattr(model, "model_name", None),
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
        results = []
        for t in labels:
            rewrite = rewriter(MeteredModel(model, Usage())) if model else None
            results.append(evaluate(rows, t, rewrite))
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
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="使用主模型改写中文查英文的查询，产生 API 费用",
    )
    args = parser.parse_args()
    if args.out.suffix != ".json":
        parser.error("--out 需要 .json 文件名")
    load_environment()
    with isolated_database():
        result = run(args.manifest, model_from_env() if args.rewrite else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    args.out.with_suffix(".md").write_text(markdown(result), encoding="utf8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
