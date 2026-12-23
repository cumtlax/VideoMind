"""用相同字幕和固定译词比较检索表现，不请求聊天模型。"""
import argparse
import json
from pathlib import Path
import re

from videomind.evaluate import evaluate
from videomind.video.media import read_srt
from videomind.rag.retrieval import Retriever


def load(name):
    return json.loads(Path("evaluation", name + ".json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--translated-only", action="store_true", help="用 v11 逻辑只检索固定译词")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 必须是正整数")
    translations = load("rewrites")
    report = {}
    for name in ("reference", "segmented", "redisjson", "postgres", "demo"):
        lecture = name in ("reference", "segmented")
        folder = ".videomind/bench5787" if lecture else ".videomind/dataset"
        source = Path("examples" if name == "demo" else folder, name + ".srt")
        index = Retriever(read_srt(source), "hybrid")
        if lecture:
            cases = load("logical_replication")
            groups = {lang: [c for c in cases if bool(re.search(r"[\u4e00-\u9fff]", c["query"])) == (lang == "zh")]
                      for lang in ("en", "zh")}
        else:
            groups = {"all": load(name)}
            if name != "demo":
                groups["zh"] = load(name + "_zh")
        if "zh" in groups:
            groups["rewrite"] = []
            for case in groups["zh"]:
                query = case["query"]
                row = dict(case, query=translations[query])
                if not args.translated_only:
                    row["original"] = query
                groups["rewrite"].append(row)
        for mode, rows in groups.items():
            index.search(rows[0]["query"])
            stats = evaluate(index, rows, args.repeat)
            report[name + "-" + mode] = stats
            print(name, mode, index.backend, stats["recall@5"], stats["mrr@5"],
                  stats["empty_negative_rate"], stats["p95_ms"], flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
