"""分段语义检索与按意图加权的历史召回。"""

from videomind.memory.learning import usable
from videomind.memory.policy import intent, score
from videomind.rag.embedding import E5_REVISION, REVISION
from videomind.rag.rerank import fuse
from videomind.rag.tokenization import normalize
from videomind.storage.vectors import missing_batches, nearest, remember_batch


def semantic(db, query, encoder):
    model = E5_REVISION + ":mean-v1" if encoder.multilingual else REVISION + ":cls-v1"
    prefix = "query: " if encoder.multilingual else "为这个句子生成表示以用于检索相关文章："
    passage = "passage: " if encoder.multilingual else ""
    for rows in missing_batches(db, model):
        matrix = encoder.encode([passage + q + "\n" + a for _, q, a, _ in rows])
        # 保留短摘要向量，并为其未覆盖的内容补建重叠片段向量。
        fragments = []
        for turn, _, short, raw in rows:
            body = usable(raw)
            if body == short or not body:
                continue
            parts = list(dict.fromkeys(body[i : i + 240] for i in range(0, len(body), 200)))
            fragments.extend((turn, n, text) for n, text in enumerate(parts))
        extra = []
        if fragments:
            vectors = encoder.encode([passage + text for _, _, text in fragments])
            extra = [(*part, vector) for part, vector in zip(fragments, vectors, strict=True)]
        remember_batch(db, model, rows, matrix, extra)
    vector = encoder.encode([prefix + query[:400]])[0]
    hits = nearest(db, model, vector)
    threshold = 0.84 if encoder.multilingual else 0.5
    return [(i, q, a) for i, q, a, distance in hits if 1 - distance >= threshold]


def recall(archive, query, encoder, limit=3):
    if limit <= 0:
        return []
    kind = intent(query).kind if query else "review"
    lexical = archive.find(query, limit=20)
    dense = semantic(archive.db, query, encoder) if encoder is not None and query else []
    # 同时命中时保留实际包含查询词的原句。
    by_id = {i: (i, q, a) for i, q, a in dense + lexical}
    ranked = fuse([i for i, *_ in lexical], [i for i, *_ in dense])
    meta = archive.db.rank_metadata(ranked)
    candidates = []
    for rank, i in enumerate(ranked):
        if i not in meta:
            continue
        importance, days = meta[i]
        if not importance or (not query and days > 90 and importance == 1):
            continue
        _, q, a = by_id[i]
        value = score(query, q, a, importance, days, rank, kind)
        candidates.append((value, i))
    selected, seen = [], set()
    for _, i in sorted(candidates, reverse=True):
        _, q, a = by_id[i]
        key = normalize(q)
        if key not in seen:
            selected.append((i, q, a))
            seen.add(key)
            if len(selected) == limit:
                break
    return sorted(selected, reverse=True) if not query else selected
