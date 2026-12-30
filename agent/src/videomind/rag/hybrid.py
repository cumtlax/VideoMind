"""在同一批可见片段上执行 BM25、pgvector、RRF 和特征重排序。"""

import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import lru_cache

from videomind.core.telemetry import trace_sink
from videomind.rag.embedding import model_id, query_vector, rank_documents
from videomind.rag.rerank import cross_rank, fuse, rerank
from videomind.rag.retrieval import Retriever, excerpt
from videomind.rag.rewrite import topic_words
from videomind.rag.tokenization import keywords, normalize
from videomind.storage.repositories import VectorRepository
from videomind.video.media import Cue


@dataclass
class SearchResult:
    hits: list
    status: str
    ranks: dict


@lru_cache(maxsize=3)
def lexical_index(cues):
    return Retriever(cues)


def _semantic(rows, query):
    return VectorRepository().nearest([r[0] for r in rows], model_id(), query_vector(query.strip()))


def search(rows, query, *, trace=None, hybrid=True, expand=True, scores=None, rewrite=None):
    # 生成摘要不作为原始证据。索引中的位置始终映射到原视频片段 UUID。
    rows = [
        r
        for r in rows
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
        index = lexical_index(tuple(cues))
        sparse = index.lexical(q, keys, range(len(cues)))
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
    # 中文查英文时，单个夹杂的英语术语未必能表达完整问题。
    cross = index.english and re.search(r"[一-鿿]", q)
    weight = 0.35 if cross and semantic and len(keys) > 2 else 1.0
    fused = fuse(lexical, semantic, weights=(weight, 1))
    ranked = rerank(index, fused, sparse, dense, keys, q, lexical_weight=weight)
    # 短句常把对象与答案分在相邻两条。防止重复的泛词挤掉强语义命中。
    if len(ranked) == 5 and lexical and len(semantic) >= 2:
        for pos in semantic[:2]:
            if pos not in ranked and dense[pos] >= 0.60 and pos not in index.noise:
                victim = next((i for i in reversed(ranked[1:]) if i not in semantic[:2]), None)
                if victim is not None:
                    ranked.remove(victim)
                    ranked.append(pos)
    stages = {"BM25": lexical, "pgvector": semantic, "RRF": fused}
    if cross and rewrite and nearest:
        pair = rewrite(query.strip(), topic_words(index))
        if pair:
            try:
                translated = _semantic(rows, pair[0])
            except (ValueError, OSError, RuntimeError):
                translated = []
            if scores is not None:
                scores["rewrite"] = pair
            if translated:
                if scores is not None:
                    _, _, fixed = cross_rank(index, pair, translated, ranked, calibrate=False)
                    scores["fixed"] = [rows[i][0] for i in fixed]
                stages["原查询"] = ranked
                extra, combined, reranked = cross_rank(index, pair, translated, ranked)
                stages.update({"英文向量": extra, "跨语言融合": combined})
                if combined:
                    ranked = reranked
                    keys |= keywords(normalize(" ".join(pair)))
                    status += "（中英双路检索）"
    pool_ids = list(dict.fromkeys([*ranked, *stages.get("跨语言融合", []), *fused]))[:30]
    if hybrid and len(pool_ids) > 1:
        try:
            order = rank_documents(query, [rows[i][4] for i in pool_ids])
            stages["特征重排"] = ranked
            ranked = [pool_ids[i] for i in order[:5]]
            status += " + 百炼重排"
        except (ValueError, OSError, RuntimeError):
            status += "（百炼重排不可用，使用特征排序）"
    stages["重排序"] = ranked
    ranks = {name: [rows[i][0] for i in order[:5]] for name, order in stages.items()}
    if scores is not None:
        # 只在离线消融时导出分数。原始向量排序不依赖 BM25 命中与否。
        scores.update(
            raw=[sid for sid, _, _ in nearest],
            indexed=nearest[0][2] if nearest else 0,
            lexical={rows[i][0]: sparse[i] for i in lexical[:20]},
            semantic={rows[i][0]: dense[i] for i in semantic},
            lexical_weight=weight,
        )
    if trace:
        trace_sink(trace)(status, {k: [str(x)[:8] for x in v] for k, v in ranks.items()})
    # 直接命中优先，再补紧邻的同类型字幕。不跨时间筛选范围、场景或长停顿。
    candidates = list(ranked)
    if expand:
        neighbors = {}
        for rank, i in enumerate(ranked):
            if rows[i][1] not in ("ASR", "SUBTITLE"):
                continue
            missing = keys - index.vocab[i]
            question = rows[i][4].rstrip().endswith(("?", "？"))
            for j in index.parents[i]:
                if j in ranked or rows[i][1] != rows[j][1] or abs(i - j) > 2:
                    continue
                # 问句后往往先补充条件，再给出答案。优先保留回答及补足查询词的相邻句。
                overlap = len(missing & index.vocab[j])
                priority = rank + abs(i - j) - 2 * min(3, overlap) - 2 * (question and j > i)
                neighbors[j] = min(priority, neighbors.get(j, priority))
        candidates.extend(sorted(neighbors, key=neighbors.get))
    selected = []
    seen = set()
    for i in candidates:
        identity = rows[i][1], index.normalized[i]
        if identity in seen:
            continue
        seen.add(identity)
        selected.append((*rows[i][:4], excerpt(cues[i], keys, limit=1200).text))
        if len(selected) == 8:
            break
    return SearchResult(selected, status, ranks)
