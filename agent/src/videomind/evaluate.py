"""对带时间标注的检索问题做本地回归评测，无聊天请求。"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from videomind.rag.retrieval import Retriever
from videomind.video.media import read_srt


def evaluate(index, cases, repeat):
    latencies, recalls, ranks, negatives, details = [], [], [], [], []
    for case in cases:
        query, windows = case["query"], case["windows"]
        for start, end in windows:
            if not 0 <= start < end or not any(c.start < end and c.end > start for c in index.cues):
                raise ValueError(f"标注区间无字幕：{query} {start}–{end}")
        for _ in range(repeat):
            before = perf_counter()
            hits = (index.search(query, original=case["original"]) if case.get("original")
                    else index.search(query))
            latencies.append((perf_counter() - before) * 1000)
        matches = [next((i for i, c in enumerate(hits, 1) if c.start < end and c.end > start), 0)
                   for start, end in windows]
        if matches:
            recalls.append(sum(bool(rank) for rank in matches) / len(matches))
            ranks.append(max(1/rank if rank else 0 for rank in matches))
        else:
            negatives.append(int(not hits))
        details.append({"query": case.get("original", query), "search_query": query,
                        "ranks": matches, "hits": [c.id for c in hits]})
    if not latencies:
        raise ValueError("评测集为空")

    def mean(items):
        return round(sum(items)/len(items), 4) if items else None

    return {"questions": len(cases), "recall@5": mean(recalls), "mrr@5": mean(ranks),
            "empty_negative_rate": mean(negatives), "queries_timed": len(latencies),
            "p95_ms": round(sorted(latencies)[math.ceil(len(latencies)*0.95)-1], 3),
            "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("srt", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--mode", choices=["keyword", "hybrid", "both"], default="both")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rewrites", type=Path, help="固定检索改写映射，离线比较原词与双查询")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 至少为 1")
    cues = read_srt(args.srt)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if args.rewrites:
        translations = json.loads(args.rewrites.read_text(encoding="utf-8"))
        cases = [dict(c, query=translations[c["query"]], original=c["query"])
                 if c["query"] in translations else c for c in cases]
    report = {}
    for mode in (["keyword", "hybrid"] if args.mode == "both" else [args.mode]):
        before = perf_counter()
        index = Retriever(cues, mode)
        setup = perf_counter() - before
        report[mode] = {"index_seconds": round(setup, 3), **evaluate(index, cases, args.repeat)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
