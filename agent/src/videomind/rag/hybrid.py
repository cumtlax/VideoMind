"""在同一批可见片段上执行 BM25、pgvector、RRF 和特征重排序。"""

import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from functools import lru_cache

from videomind.rag.chunking import SCREENS, SPEECH, with_neighbors
from videomind.rag.embedding import model_id, query_vector, rank_documents
from videomind.rag.rerank import cross_rank, fuse, rerank
from videomind.rag.retrieval import Retriever, excerpt
from videomind.rag.rewrite import topic_words
from videomind.rag.tokenization import keywords, normalize
from videomind.rag.tokenization import terms as terms_from
from videomind.runtime.telemetry import trace_sink
from videomind.storage.repositories import VectorRepository
from videomind.video.media import Cue
from videomind.video.tables import normalize_ocr, table_excerpt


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


_AMOUNT = re.compile(
    r"(?:多少|几|若干)\s*(?:毫升|毫克|千克|公斤|克|斤|升|个|片|块|颗|勺|瓶|杯)\s*(?:的)?([\u4e00-\u9fff])"
)
_GENERIC = {"视频", "画面", "显示", "看到", "内容", "什么", "可以", "这个", "字幕", "文字", "出现", "多少"}


_SCREEN_QUERY = re.compile(r"分辨率|2k|1\.5k|1080p|720p|屏幕|护眼屏|刷新率|调光", re.IGNORECASE)
_SCREEN_TERMS = frozenset(terms_from("护眼屏 刷新率 分辨率 屏幕 调光 1.5k 2k 1080p 720p 2800 1272"))


def query_terms(query):
    """中文双字切分可能漏掉紧随量词的单字对象。"""
    terms = keywords(query)
    terms.update(_AMOUNT.findall(query))
    if _SCREEN_QUERY.search(query):
        terms.update(_SCREEN_TERMS)
    return terms


def reserve_modalities(rows, ranked, keys, sparse, dense, index):
    """同一任务和时间窗内补充独立命中，不增加网络请求或替换全局首选。"""
    if not any(row[1] in SCREENS for row in rows):
        return []
    keys = keys - _GENERIC
    singles = {k for k in keys if len(k) == 1 and not k.isascii()}
    buckets = {"OCR": [], "FRAME_DESCRIPTION": [], "speech": []}
    for i, (_, kind, _, _, text) in enumerate(rows):
        if kind not in SCREENS and kind not in SPEECH:
            continue
        group = "speech" if kind in SPEECH else kind
        if group == "speech" and not singles and i not in sparse and i not in dense:
            continue
        overlap = keys & index.vocab[i]
        overlap.update(k for k in singles if k in text)
        if not overlap and i not in dense:
            continue
        score = (len(overlap), dense.get(i, 0), sparse.get(i, 0))
        buckets[group].append((score, i))
    extra = []
    for group, count in (("OCR", 2), ("FRAME_DESCRIPTION", 1), ("speech", 1)):
        seen = set()
        for _, i in sorted(buckets[group], key=lambda pair: pair[0], reverse=True):
            signature = index.normalized[i]
            if signature in seen:
                continue
            seen.add(signature)
            if i not in ranked:
                extra.append((len(seen), i))
            if len(seen) == count:
                break
    # 先保留每种模态的首选，再给同模态的第二个命中分配余量。
    extra.sort(key=lambda pair: pair[0])
    return [i for _, i in extra[:max(0, 8 - len(ranked))]]


def search(rows, query, *, trace=None, hybrid=True, expand=True, scores=None, rewrite=None):
    # 生成摘要不作为原始证据。索引中的位置始终映射到原视频片段 UUID。
    rows = [
        (*r[:4], normalize_ocr(r[4])) if r[1] == "OCR" else r
        for r in rows
        if r[1] in ("SUBTITLE", "ASR", "OCR", "FRAME_DESCRIPTION", "VIDEO_METADATA") and r[4].strip()
    ]
    if not rows:
        return SearchResult([], "无已提交资料", {})
    cues = [Cue(str(sid), a / 1000, b / 1000, text) for sid, _, a, b, text in rows]
    q = normalize(query)
    keys = query_terms(q)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if hybrid:
            future = pool.submit(copy_context().run, _semantic, rows, query)
        index = lexical_index(tuple(cues), tuple(r[1] for r in rows))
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

    def passage(i):
        cue = cues[i]
        if rows[i][1] == "OCR" and len(cue.text) > 1200:
            table = table_excerpt(cue.text, keys, 1200)
            if table:
                return table
        return excerpt(cue, keys, limit=1200).text

    if hybrid and len(pool_ids) > 1:
        try:
            order = rank_documents(query, [passage(i) for i in pool_ids])
            stages["特征重排"] = ranked
            ranked = [pool_ids[i] for i in order[:5]]
            status += " + 百炼重排"
        except (ValueError, OSError, RuntimeError):
            status += "（百炼重排不可用，使用特征排序）"
    stages["重排序"] = ranked
    reserved = reserve_modalities(rows, ranked, keys, sparse, dense, index)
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
            lexical_weight=weight,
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
