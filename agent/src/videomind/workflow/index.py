"""按段增量建立百炼索引，支持已有资料增量补建。"""

from hashlib import sha256

from videomind.rag.embedding import BATCH, DIM, encode, model_id
from videomind.storage.repositories import VectorRepository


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
