"""只读评测 v24 已解析的短视频。运行前同一会话中需包含这四个本地样本。"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from videomind.config import load_environment
from videomind.rag.hybrid import search
from videomind.storage.v24_database import connection
from videomind.storage.v24_repositories import (
    SegmentRepository,
    TaskRepository,
    VideoRepository,
)
from videomind.workflow.media import MediaProcessor

# 时间窗为原片秒数，按已核对的转写片段或英文字幕定位。None 是无关问题。
CASES = {
    "pork_elbow": [
        ("为什么要把肘子划开", (0, 25)),
        ("温水要泡多久", (31, 48)),
        ("高压锅里猪皮应该朝哪一面", (97, 115)),
        ("数据库事务隔离级别", None),
    ],
    "keyboard": [
        ("奥地利键盘售价", (41.8, 46)),
        ("为什么选轨迹球", (120.2, 126)),
        ("磁吸数据线的用途", (142.1, 145)),
        ("烘焙法棍的温度", None),
    ],
    "excel_pivot": [
        ("插入选项卡", (91, 110)),
        ("如何放置在现有工作表", (211, 230)),
        ("右键显示字段列表", (480.3, 500)),
        ("How to bake sourdough bread", None),
    ],
    "Primitive Technology Wood ash & crushed terracotta mortar": [
        ("ratio of terracotta to ash", (533.2, 535)),
        ("sample tested in water", (673.1, 674)),
        ("用石头打碎旧砖块", (474.1, 476)),
        ("machine learning gradient descent", None),
    ],
}


def evaluate(session):
    with connection() as db:
        row = db.execute(
            """SELECT c.id FROM conversations c JOIN users u ON u.id=c.user_id
                WHERE c.title=%s AND u.external_key=%s""",
            (session, "cli:" + session),
        ).fetchone()
    if not row:
        raise ValueError("找不到测试会话")
    cid = row[0]
    videos = TaskRepository().videos_for_conversation(cid)
    timings = []
    scores = {}
    for title, cases in CASES.items():
        targets = [r for r in videos if r.source_type == "LOCAL" and r.title == title and r.status == "READY"]
        if len(targets) != 1:
            raise ValueError(f"{title} 需要一个已完成的本地任务")
        video = targets[0]
        path = Path(VideoRepository().get(video.id).media_path)
        duration = MediaProcessor().inspect(path).duration_ms
        if not duration or not 0 < duration <= 1800000 or duration != video.duration_ms:
            raise ValueError(f"{title} 时长未知、发生变化或超过30分钟")
        for query, window in cases:
            start = perf_counter()
            rows = SegmentRepository().evidence(cid, video.task_id)
            result = search(rows, query, expand=False)
            timings.append(1000 * (perf_counter() - start))
            if not result.status.startswith("BM25 +") or "缺失" in result.status:
                raise ValueError(result.status)
            times = {sid: (a / 1000, b / 1000) for sid, _, a, b, _ in rows}
            for stage, ids in result.ranks.items():
                rank = next(
                    (
                        i
                        for i, sid in enumerate(ids, 1)
                        if window and times[sid][0] < window[1] and times[sid][1] > window[0]
                    ),
                    0,
                )
                scores.setdefault(stage, []).append((window, rank, len(ids)))
            print(title[:10], query, rank if window else f"负例候选 {len(ids)}")
    for stage, results in scores.items():
        positive = [r for w, r, _ in results if w]
        negative = [n for w, _, n in results if not w]
        print(
            stage,
            f"Hit@5 {sum(bool(r) for r in positive)}/{len(positive)} MRR@5 {sum(1 / r for r in positive if r) / len(positive):.3f} false positives {sum(bool(n) for n in negative)}/{len(negative)}",
        )
    print(f"首次 {timings[0]:.1f} ms，后续中位数 {median(timings[1:]):.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    load_environment()
    evaluate(parser.parse_args().session)
