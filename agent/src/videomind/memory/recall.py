"""增量向量化旧问答，再按 RRF 合并关键词与语义排名。"""
from videomind.rag.embedding import E5_REVISION, REVISION
from videomind.rag.rerank import fuse
from videomind.storage.vectors import missing_batches, nearest, remember_batch


def semantic(db, query, encoder):
    model = E5_REVISION + ":mean-v1" if encoder.multilingual else REVISION + ":cls-v1"
    prefix = "query: " if encoder.multilingual else "为这个句子生成表示以用于检索相关文章："
    passage = "passage: " if encoder.multilingual else ""
    for rows in missing_batches(db, model):
        matrix = encoder.encode([passage + q + "\n" + a for _, q, a in rows])
        remember_batch(db, model, rows, matrix)
    vector = encoder.encode([prefix + query[:400]])[0]
    hits = nearest(db, model, vector)
    threshold = 0.84 if encoder.multilingual else 0.5
    return [(i, q, a) for i, q, a, distance in hits if 1 - distance >= threshold]


def recall(archive, query, encoder, limit=3):
    lexical = archive.find(query, limit=20)
    dense = semantic(archive.db, query, encoder)
    by_id = {i: (i, q, a) for i, q, a in lexical + dense}
    ranked = fuse([i for i, *_ in lexical], [i for i, *_ in dense])
    result, seen = [], set()
    for i in ranked:
        _, question, _ = by_id[i]
        if question not in seen:
            result.append(by_id[i])
            seen.add(question)
            if len(result) == limit:
                break
    return result
