"""索引和查询共用同一模型版本、文本规范化和前缀。"""

from functools import lru_cache

import numpy as np

from videomind.core.observability import span
from videomind.rag.embedding import E5_REVISION, Encoder

MODEL = f"multilingual-e5-small:{E5_REVISION}:mean-raw-v1"
DIM = 384


@lru_cache(maxsize=1)
def encoder():
    return Encoder()


def encode(texts, *, query=False):
    prefix = "query: " if query else "passage: "
    try:
        with span("embedding", model=MODEL, count=len(texts), role="query" if query else "passage"):
            matrix = encoder().encode([prefix + text.strip() for text in texts])
    except Exception as exc:
        raise ValueError("本地 E5 模型不可用") from exc
    if (
        matrix.shape != (len(texts), DIM)
        or not np.isfinite(matrix).all()
        or (np.linalg.norm(matrix, axis=1) == 0).any()
    ):
        raise ValueError("E5 向量格式异常")
    return matrix


@lru_cache(maxsize=64)
def query_vector(text):
    return encode([text], query=True)[0]
