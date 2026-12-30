import math
from collections import defaultdict

from videomind.rag.tokenization import keywords, normalize

_DIGITS = str.maketrans("零一二三四五六七八九", "0123456789")


def _digit_phrases(text):
    """只为重排提取含数字的短语，原文与事实校验不做数字替换。"""
    folded = text.translate(_DIGITS)
    return {folded[i:i+3] for i in range(len(folded)-2)
            if any(ch.isdigit() for ch in folded[i:i+3])}


def fuse(*rankings, weights=None):
    scores = defaultdict(float)
    for n,ranking in enumerate(rankings):
        for rank, i in enumerate(ranking[:20], 1):
            scores[i] += (weights[n] if weights else 1) / (10 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def rerank(index, candidates, lexical, dense, keys, query, *, lexical_weight=1.0):
    """在有限候选上结合召回排名、罕见词覆盖、短语命中及语段支持。"""
    weights = {k: math.log((len(index.cues)+1)/(len(index.postings[k])+0.5))
               for k in sorted(keys) if k in index.postings}
    total = sum(weights.values()) or 1
    bm_max = max(lexical.values(), default=1)
    positions = {i: rank for rank, i in enumerate(candidates)}
    peak = max(dense.values(), default=0)
    # 口语中的助词或倒装会打断双字词。只在已召回的候选内补充稀有单字信号，
    # 不用单字扩大召回或绕过语义阈值。
    han = sorted({ch for ch in query if ch in index.han_df})
    char_weights = {
        ch: math.log((len(index.cues) + 1) / (index.han_df[ch] + 0.5)) ** 2 for ch in han
    } if len(han) >= 4 and not index.english else {}
    char_total = sum(char_weights.values()) or 1
    phrases = _digit_phrases(query) if query.translate(_DIGITS) != query else set()

    def score(i):
        text = index.normalized[i]
        direct = index.vocab[i]
        nearby = set().union(*(index.vocab[j] for j in index.parents[i]))
        coverage = sum(w for k, w in weights.items() if k in direct) / total
        support = sum(w for k, w in weights.items() if k in nearby) / total
        semantic = max(0, 1 - (peak - dense[i]) / 0.06) if i in dense else 0
        chars = sum(w for ch, w in char_weights.items() if ch in text) / char_total
        base = (0.32 / (1 + positions[i] / 5) + 0.26 * semantic
                + lexical_weight * (0.20 * lexical.get(i, 0) / bm_max + 0.16 * coverage
                + 0.06 * support) + 0.15 * (query in text))
        score = 0.65 * base + 0.35 * chars if char_weights else base
        if phrases and any(ch.isdigit() for ch in text):
            score += 0.16 * min(2, len(phrases & _digit_phrases(text)))
        return score
    ranked = sorted(candidates, key=score, reverse=True)
    # 完全相同的字幕优先只留一处，但不丢失只剩重复行的结果。
    selected, duplicates, texts = [], [], set()
    for i in ranked:
        text = index.normalized[i]
        (duplicates if text in texts else selected).append(i)
        texts.add(text)
    return (selected + duplicates)[:5]


def cross_rank(index, pair, nearest, original, *, calibrate=True):
    """对译文单独判定置信度。只合并同一授权范围内的片段序号。"""
    sentence, terms = map(normalize, pair)
    core = keywords(sentence)
    extras = keywords(terms) - core
    scope = range(len(index.cues))
    lexical = index.lexical(sentence, core, scope)
    # 扩展词只帮助排序，不能单独作为降低阈值的依据。
    peak = nearest[0][1]
    gap = peak - nearest[-1][1]
    matched = core.intersection(index.postings)
    supported = len(matched) >= 2 and len(matched) >= 0.4 * len(core)
    distinct = len(nearest) >= 3 and gap >= 0.035
    # 只有译文核心词被覆盖，或相似度明显分层且前列有词法佐证，才降低门槛。
    agreement = any(index.positions[str(sid)] in lexical for sid, _, _ in nearest[:3])
    floor = 0.38 if calibrate and (supported or (distinct and agreement)) else 0.50
    threshold = max(floor, peak - (0.18 if supported else 0.12))
    dense = {index.positions[str(sid)]: sim for sid, sim, _ in nearest if sim >= threshold and str(sid) in index.positions}
    if not dense:
        return [], [], list(original)
    for i, score in index.lexical(terms, extras, scope).items():
        lexical[i] += 0.35 * score
    sparse = sorted(lexical, key=lambda i: (-lexical[i], i))
    semantic = list(dense)
    combined = fuse(sparse, semantic, original, weights=(0.85, 1, 0.7))
    ranked = rerank(index, combined, lexical, dense, core, sentence)
    # 译文不能完全挤掉原查询的首位命中，尤其是含英文标识符的混合查询。
    if original and original[0] not in ranked:
        ranked = ranked[:4] + [original[0]]
    # 前两名出现同样的一组核心词时，以原始语义排序打破平局，避免扩展词主导。
    if original and len(ranked) >= 2 and ranked[1] == original[0]:
        overlap = core & index.vocab[ranked[0]]
        if overlap and overlap == core & index.vocab[ranked[1]]:
            ranked[0], ranked[1] = ranked[1], ranked[0]
    return semantic, combined, ranked
