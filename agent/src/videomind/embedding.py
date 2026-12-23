"""BGE 和多语言 E5 共用 ONNX 运行时。仅显式安装时联网。"""
from hashlib import sha256
from pathlib import Path
from videomind.database import connection
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from pgvector import Vector

REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
MODEL = Path(".videomind/models/bge-small-zh-v1.5")
FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


E5 = MODEL.parent / "multilingual-e5-small"
E5_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
E5_FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def ensure_model(download=False, multilingual=False):
    folder, revision, files = (E5, E5_REVISION, E5_FILES) if multilingual else (MODEL, REVISION, FILES)
    for name, digest in files.items():
        target = folder / Path(name).name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise ValueError(f"缺少完整的 {folder.name} 模型，可加 --download-model 安装")
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/Xenova/{folder.name}/resolve/{revision}/{name}"
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / target.name
            with urlopen(url, timeout=120) as response, staged.open("wb") as f:
                check = sha256()
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
                    check.update(chunk)
            if check.hexdigest() != digest:
                raise ValueError(f"{name} 校验失败")
            staged.replace(target)


class Encoder:
    multilingual = False

    def __init__(self, multilingual=False):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.multilingual = multilingual
        folder = E5 if multilingual else MODEL
        ensure_model(multilingual=multilingual)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=1 if multilingual else 0)
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"), options,
                                           providers=["CPUExecutionProvider"])

    def encode(self, texts):
        batches = []
        for i in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[i:i+16])
            inputs = {key: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                      for key, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                        ("token_type_ids", "type_ids")]}
            hidden = self.session.run(None, {x.name: inputs[x.name] for x in self.session.get_inputs()})[0]
            if self.multilingual:
                mask = inputs["attention_mask"][:, :, None].astype("float32")
                pooled = (hidden * mask).sum(1) / mask.sum(1)
            else:
                pooled = hidden[:, 0, :]
            batches.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.concatenate(batches)

    def index(self, texts, refresh=False):
        matrix, count = self.incremental(texts, refresh=refresh)
        return matrix, "新建缓存" if count else "命中缓存"

    def incremental(self, texts, previous=None, refresh=False):
        """复用上一快照和数据库中的文本向量，只编码新增或变化的块。"""
        prefix = E5_REVISION + ":mean-v1:" if self.multilingual else REVISION + ":cls-v1:"
        dim = 384 if self.multilingual else 512
        old = previous or {}
        vectors = {t: old[t] for t in texts if t in old}
        pending = {sha256((prefix+t).encode()).hexdigest(): t for t in texts if t not in vectors}
        if not pending:
            return np.stack([vectors[t] for t in texts]), 0
        if not refresh:
            keys = list(pending)
            with connection() as conn:
                for start in range(0, len(keys), 400):
                    rows = conn.execute("SELECT key,embedding FROM subtitle_vectors WHERE key=ANY(%s)",
                                        (keys[start:start+400],))
                    for key, vector in rows:
                        if isinstance(vector, Vector):
                            vector = vector.to_numpy()
                        if vector.shape == (dim,) and np.isfinite(vector).all():
                            vectors[pending.pop(key)] = vector
        if pending:
            new = self.encode([("passage: " if self.multilingual else "") + t for t in pending.values()])
            if new.shape != (len(pending), dim) or not np.isfinite(new).all():
                raise ValueError("增量编码结果格式错误")
            vectors.update(zip(pending.values(), new))
            with connection() as conn, conn.transaction(), conn.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO subtitle_vectors VALUES(%s,%s)
                    ON CONFLICT(key) DO UPDATE SET embedding=excluded.embedding""",
                    [(key, vectors[pending[key]]) for key in sorted(pending)])
        return np.stack([vectors[t] for t in texts]), len(pending)
