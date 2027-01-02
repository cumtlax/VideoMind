"""在同一批可见片段上执行 BM25、pgvector、RRF 和模型重排序。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import lru_cache

from videomind.rag.embedding import model_id, query_vector, rank_documents
from videomind.rag.retrieval import (
    SPEECH,
    Retriever,
    excerpt,
    fuse,
    with_neighbors,
)
from videomind.rag.tokenization import keywords, normalize
from videomind.runtime.telemetry import trace_sink
from videomind.storage.repositories import VectorRepository
from videomind.video.media import Cue


@dataclass
class SearchResult:
    hits: list
    status: str
    ranks: dict


@lru_cache(maxsize=3)
def lexical_index(cues, kinds):
    return Retriever(cues, kinds)


def _semantic(rows, query):
    return VectorRepository().nearest([r[0] for r in rows], model_id(), query_vector(query.strip()))


def reserve_modalities(rows, ranked, fused, index):
    """按融合顺序补齐不同来源。题面与代码通常位于两张不同的 OCR 帧。"""
    seen = {"speech": set(), "OCR": set(), "FRAME_DESCRIPTION": set()}
    extra = []
    for i in dict.fromkeys([*ranked, *fused]):
        kind = rows[i][1]
        group = seen.get("speech" if kind in SPEECH else kind)
        if group is None or len(group) >= (2 if kind == "OCR" else 1):
            continue
        signature = index.normalized[i]
        if signature not in group:
            if i not in ranked:
                extra.append((len(group), i))
            group.add(signature)
    extra.sort(key=lambda item: item[0])
    return [i for _, i in extra[:8-len(ranked)]]


def search(rows, query, *, trace=None, hybrid=True, expand=True, scores=None):
    # 生成摘要不作为原始证据。索引中的位置始终映射到原视频片段 UUID。
    rows = [
        r for r in rows
        if r[1] in ("SUBTITLE", "ASR", "OCR", "FRAME_DESCRIPTION", "VIDEO_METADATA") and r[4].strip()
    ]
    if not rows:
        return SearchResult([], "无已提交资料", {})
    cues = [Cue(str(sid), a / 1000, b / 1000, text) for sid, _, a, b, text in rows]
    q = normalize(query)
    keys = keywords(q)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if hybrid:
            future = pool.submit(copy_context().run, _semantic, rows, query)
        index = lexical_index(tuple(cues), tuple(r[1] for r in rows))
        sparse = index.lexical(q, keys)
    nearest = []
    dense = {}
    status = "BM25"
    if hybrid:
        try:
            nearest = future.result()
            if nearest:
                status = "BM25 + pgvector + RRF"
                if nearest[0][2] < len(rows):
                    status += "（部分向量缺失，未索引片段只用 BM25）"
                peak = nearest[0][1]
                threshold = max(0.38 if sparse else 0.50, peak - 0.18)
                dense = {index.positions[str(sid)]: score for sid, score, _ in nearest if score >= threshold and str(sid) in index.positions}
            else:
                status = "降级为 BM25（暂无匹配版本向量）"
        except (ValueError, OSError, RuntimeError):
            status = "降级为 BM25（向量检索不可用）"
    lexical = sorted(sparse, key=lambda i: (-sparse[i], i))
    semantic = sorted(dense, key=dense.get, reverse=True)
    fused = fuse(semantic, lexical)
    ranked = fused[:5]
    stages = {"BM25": lexical, "pgvector": semantic, "RRF": fused}
    pool_ids = fused[:30]

    def passage(i):
        return excerpt(cues[i], keys, limit=1200).text

    if hybrid and len(pool_ids) > 1:
        try:
            order = rank_documents(query, [passage(i) for i in pool_ids])
            ranked = [pool_ids[i] for i in order[:5]]
            status += " + 百炼重排"
        except (ValueError, OSError, RuntimeError):
            status += "（百炼重排不可用，使用融合排序）"
    stages["重排序"] = ranked
    reserved = reserve_modalities(rows, ranked, fused, index)
    if reserved:
        stages["分模态补充"] = reserved
    ranks = {name: [rows[i][0] for i in order[:5]] for name, order in stages.items()}
    if scores is not None:
        # 只在离线消融时导出分数。原始向量排序不依赖 BM25 命中与否。
        scores.update(
            raw=[sid for sid, _, _ in nearest],
            indexed=nearest[0][2] if nearest else 0,
            lexical={rows[i][0]: sparse[i] for i in lexical[:20]},
            semantic={rows[i][0]: dense[i] for i in semantic},
        )
    if trace:
        trace_sink(trace)(status, {k: [str(x)[:8] for x in v] for k, v in ranks.items()})
    primary = [rows[i] for i in (*ranked, *reserved)]
    candidates = with_neighbors(primary, rows, limit=8, query=query) if expand else primary
    selected = []
    seen = set()
    for row in candidates:
        i = index.positions[str(row[0])]
        identity = row[1], index.normalized[i]
        if identity in seen:
            continue
        seen.add(identity)
        selected.append((*row[:4], passage(i)))
    return SearchResult(selected, status, ranks)
