from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from videomind.storage.database import connection
from videomind.rag.embedding import Encoder, MODEL, REVISION
from hashlib import sha256
from videomind.video.media import Cue
from videomind.rag.retrieval import Retriever
from videomind.rag.chunking import chunks


class RetrievalTests(unittest.TestCase):
    def test_split_and_boundary(self):
        rows = [Cue("A", 0, 1, "字"*230+"跨越边界"*10),
                Cue("B", 2, 3, "锁过期"), Cue("C", 50, 60, "下节课")]
        pieces = list(chunks(rows))
        self.assertTrue(all(len(text) <= 241 for text, _ in pieces))
        self.assertEqual(pieces[0][0][-32:], pieces[1][0][:32])
        self.assertEqual([ids for _, ids in pieces if len(ids) > 1], [(0, 1)])
        self.assertEqual(Retriever(rows, "keyword").search("锁"), [rows[1]])

    def test_semantic_only_and_duplicate_hits(self):
        rows = [Cue("A", 0, 2, "商品售罄"), Cue("B", 2, 5, "无法下单")]
        with patch("videomind.rag.retrieval.Encoder") as encoder:
            encoder.return_value.index.return_value = (np.array([[0.8], [0.1], [0.95]]), "test")
            encoder.return_value.encode.return_value = np.array([[1.]])
            self.assertEqual(Retriever(rows, "hybrid").search("缺货"), rows)
            encoder.return_value.index.return_value = (np.array([[0.2], [0.48], [0.51]]), "test")
            self.assertEqual(Retriever(rows, "hybrid").search("缺货"), rows[::-1])
            encoder.return_value.encode.return_value = np.array([[0.]])
            self.assertEqual(Retriever(rows, "hybrid").search("天气"), [])

    def test_cache_content_and_corruption(self):
        encoder = Encoder.__new__(Encoder)
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(
            encoder, "encode", return_value=np.ones((1, 512), dtype=np.float32)
        ) as encode:
            encoder.index(["初稿"], refresh=True)
            encoder.index(["初稿"])
            self.assertEqual(encode.call_count, 1)
            key = sha256((REVISION + ":cls-v1:初稿").encode()).hexdigest()
            with connection() as conn:
                conn.execute("UPDATE subtitle_vectors SET embedding='[1]' WHERE key=%s", (key,))
            encoder.index(["初稿"])
            encoder.index(["改稿" + tmp])
            encoder.index(["改稿" + tmp], refresh=True)
            self.assertEqual(encode.call_count, 4)

    @unittest.skipUnless((MODEL / "model_quantized.onnx").exists(), "未安装本地 BGE")
    def test_real_semantic_retrieval(self):
        rows = [Cue("A", 0, 10, "大量键同时过期可能造成缓存雪崩，可以给过期时间增加随机偏移。"),
                Cue("B", 30, 40, "Redis 的 RDB 持久化通过快照保存某个时间点的数据。")]
        question = "如何防止众多键一起失效"
        self.assertEqual(Retriever(rows, "keyword").search(question), [])
        index = Retriever(rows, "hybrid")
        self.assertEqual(index.search(question), [rows[0]])
        self.assertEqual(index.search("如何烤面包"), [])
