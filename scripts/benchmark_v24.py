"""使用独立的 VIDEOMIND_TEST_DSN 比较同一批标注上的检索结果。"""

import argparse
import json
import os

from evaluation_paths import labels, transcript
from videomind.rag.hybrid import search
from videomind.storage.v24_database import initialize, use_v24_database
from videomind.storage.v24_repositories import (
    ConversationRepository,
    SegmentRepository,
    TaskRepository,
    UserRepository,
)
from videomind.workflow.pipeline import VideoWorkflow


def evaluate(name):
    path = transcript(name.removesuffix("_zh")).resolve()
    cases = json.loads(labels(name).read_text(encoding="utf-8-sig"))
    user = UserRepository().get_or_create("benchmark-v24")
    session = ConversationRepository().get_or_create(user, str(path))
    video, task, _ = TaskRepository().register(
        session, str(path), "LOCAL", path.stem, str(path.stat().st_mtime_ns)
    )
    VideoWorkflow().run(path, video_id=video, task_id=task)
    rows = SegmentRepository().evidence(session, task)
    times = {sid: (a / 1000, b / 1000) for sid, _, a, b, _ in rows}
    print(name, len(rows), "条", flush=True)
    scores = {}
    for case in cases:
        result = search(rows, case["query"], expand=False)
        if not result.status.startswith("BM25 +") or "缺失" in result.status:
            raise ValueError(result.status)
        for method, ids in result.ranks.items():
            rank = next(
                (
                    n
                    for n, sid in enumerate(ids, 1)
                    if any(times[sid][0] < b and times[sid][1] > a for a, b in case["windows"])
                ),
                0,
            )
            scores.setdefault(method, []).append((bool(case["windows"]), rank, len(ids)))
    for method, items in scores.items():
        ranks = [r for positive, r, _ in items if positive]
        negatives = [n for positive, _, n in items if not positive]
        print(
            method,
            f"Hit@5={sum(bool(r) for r in ranks)}/{len(ranks)} MRR@5={sum(1 / r for r in ranks if r) / max(len(ranks), 1):.3f} 无答案误召回={sum(bool(n) for n in negatives)}/{len(negatives)}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "datasets",
        nargs="*",
        default=None,
        choices=["demo", "redisjson", "redisjson_zh", "postgres", "postgres_zh"],
    )
    args = parser.parse_args()
    os.environ["VIDEOMIND_SCHEMA"] = "videomind_v24_bench"
    if not os.getenv("VIDEOMIND_TEST_DSN"):
        parser.error("请指定独立的 VIDEOMIND_TEST_DSN")
    with use_v24_database(os.environ["VIDEOMIND_TEST_DSN"]):
        initialize()
        for dataset in args.datasets or ["demo"]:
            evaluate(dataset)
