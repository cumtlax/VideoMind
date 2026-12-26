import math
from collections import defaultdict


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

    def score(i):
        text = index.normalized[i]
        direct = index.vocab[i]
        nearby = set().union(*(index.vocab[j] for j in index.parents[i]))
        coverage = sum(w for k, w in weights.items() if k in direct) / total
        support = sum(w for k, w in weights.items() if k in nearby) / total
        semantic = max(0, 1 - (peak - dense[i]) / 0.06) if i in dense else 0
        return (0.32 / (1 + positions[i] / 5) + 0.26 * semantic
                + lexical_weight * (0.20 * lexical.get(i, 0) / bm_max + 0.16 * coverage
                + 0.06 * support) + 0.15 * (query in text))
    ranked = sorted(candidates, key=score, reverse=True)
    # 完全相同的字幕优先只留一处，但不丢失只剩重复行的结果。
    selected, duplicates, texts = [], [], set()
    for i in ranked:
        text = index.normalized[i]
        (duplicates if text in texts else selected).append(i)
        texts.add(text)
    return (selected + duplicates)[:5]
