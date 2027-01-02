"""百炼云端检索。模型和维度共同标识向量空间。"""
from functools import lru_cache
from hashlib import sha256

import httpx
import numpy as np

from videomind.config import asr_settings, embedding_model, rerank_model
from videomind.runtime.resources import slot
from videomind.runtime.telemetry import measure
from videomind.storage.repositories import VectorRepository

DIM = 2560
BATCH = 10


def model_id():
    return f"{embedding_model()}:{DIM}:v1"


@lru_cache(maxsize=1)
def _client():
    return httpx.Client(follow_redirects=False)


def _post(stage, endpoint, payload, timeout):
    key, host = asr_settings()
    with measure(stage, model=payload["model"]) as event, slot("RETRIEVAL", event):
        try:
            response = _client().post(host + endpoint, headers={"Authorization": "Bearer " + key},
                                      json=payload, timeout=timeout)
            if event is not None:
                event["http_status"] = response.status_code
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("百炼响应格式错误")  # noqa: TRY004 - 统一触发检索降级
            if event is not None:
                event["input_tokens"] = (data.get("usage") or {}).get("total_tokens")
            return data
        except httpx.HTTPError as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else "网络异常"
            raise ValueError(f"百炼 {stage} 请求失败 ({code})") from None


def encode(texts, *, query=False):
    matrix = np.empty((len(texts), DIM), dtype=np.float32)
    for start in range(0, len(texts), BATCH):
        batch = [text.strip() for text in texts[start:start+BATCH]]
        payload = {"model": embedding_model(), "input": batch, "dimensions": DIM}
        data = _post("embedding", "/compatible-mode/v1/embeddings", payload, 8 if query else 30)
        try:
            rows = sorted(data["data"], key=lambda x: x["index"])
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError
            values = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            if (values.shape != (len(batch), DIM) or not np.isfinite(values).all()
                    or (np.linalg.norm(values, axis=1) == 0).any()):
                raise ValueError
            matrix[start:start+len(batch)] = values
        except (TypeError, KeyError, ValueError, OverflowError):
            raise ValueError("百炼向量格式异常") from None
    return matrix


@lru_cache(maxsize=64)
def _query(version, text):
    return encode([text], query=True)[0]


def query_vector(text):
    return _query(model_id(), text)


def rank_documents(query, documents):
    payload = {"model": rerank_model(),
               "query": query[:1500], "documents": [text[:2200] for text in documents],
               "top_n": len(documents)}
    data = _post("rerank", "/compatible-api/v1/reranks", payload, 6)
    try:
        order = [r["index"] for r in data["results"]]
        if any(type(i) is not int for i in order) or sorted(order) != list(range(len(documents))):
            raise ValueError
        return order
    except (TypeError, KeyError, ValueError):
        raise ValueError("百炼重排返回的序号不完整") from None


class IndexService:
    def __init__(self, vectors=None):
        self.vectors = vectors or VectorRepository()

    def index(self, segment_ids, texts):
        items = {
            sid: (text, sha256(text.encode()).hexdigest())
            for sid, text in zip(segment_ids, texts, strict=True)
        }
        if not items:
            return 0
        existing = self.vectors.hashes(list(items), model_id(), DIM)
        missing = [sid for sid, (_, digest) in items.items() if existing.get(sid) != digest]
        for start in range(0, len(missing), BATCH):
            ids = missing[start : start + BATCH]
            matrix = encode([items[sid][0] for sid in ids])
            self.vectors.write_batch(
                model_id(), [(sid, items[sid][1], v) for sid, v in zip(ids, matrix, strict=True)]
            )
        return len(missing)

    def backfill(self):
        after = None
        count = 0
        while rows := self.vectors.ready_batch(after):
            count += self.index(*zip(*rows, strict=True))
            after = rows[-1][0]
        return count
