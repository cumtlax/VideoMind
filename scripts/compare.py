"""检索修复复测。--rewrite 显式启用付费的中文到英语查询改写。"""
import argparse
import json
import sys
from pathlib import Path

from videomind.evaluate import evaluate
from videomind.video.media import read_srt
from videomind.rag.retrieval import Retriever


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("srt", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("--rewrite", action="store_true")
    args = p.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    index = Retriever(read_srt(args.srt), "hybrid")
    result = {"backend": index.backend, "original": evaluate(index, cases, 5)}
    if args.rewrite:
        import re
        from videomind.config import model_from_env
        from videomind.rag.rewrite import rewrite
        from videomind.core.runtime import MeteredModel, Usage

        usage = Usage(limit=sum(bool(re.search(r"[\u4e00-\u9fff]", c["query"])) for c in cases))
        model = MeteredModel(model_from_env(), usage)
        translated = [dict(c, query=rewrite(model, c["query"]), original=c["query"])
                      if index.english and re.search(r"[\u4e00-\u9fff]", c["query"]) else c for c in cases]
        result["queries"] = translated
        result["rewritten"] = evaluate(index, translated, 5)
        result["usage"] = usage.summary()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
