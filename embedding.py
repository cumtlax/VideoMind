"""BGE 中文小模型。只有显式安装模型时才访问网络。"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

REVISION = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
MODEL = Path(".videomind/models/bge-small-zh-v1.5")
FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


def ensure_model(download=False):
    for name, digest in FILES.items():
        target = MODEL / Path(name).name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise ValueError("缺少完整的 BGE 模型，可加 --download-model 安装")
        MODEL.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{REVISION}/{name}"
        with urlopen(url, timeout=90) as response:
            data = response.read(25_000_000)
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{name} 校验失败")
        with TemporaryDirectory(dir=MODEL) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes(data)
            staged.replace(target)


class Encoder:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ensure_model()
        self.tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(MODEL / "model_quantized.onnx"), options,
                                           providers=["CPUExecutionProvider"])

    def encode(self, texts):
        batches = []
        for i in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[i:i+16])
            inputs = {key: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                      for key, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                        ("token_type_ids", "type_ids")]}
            cls = self.session.run(None, inputs)[0][:, 0, :].copy()
            batches.append(cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12))
        return np.concatenate(batches)

    def index(self, texts, refresh=False):
        key = sha256((REVISION + ":cls-v1:" + "\0".join(texts)).encode()).hexdigest()
        folder = Path(".videomind/index")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{key}.npy"
        if not refresh and path.is_file():
            try:
                matrix = np.load(path, allow_pickle=False)
                if (matrix.shape == (len(texts), 512) and matrix.dtype == np.float32
                        and np.isfinite(matrix).all()):
                    return matrix, "命中缓存"
            except (ValueError, OSError, EOFError):
                pass
        matrix = self.encode(texts)
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "vectors.npy"
            np.save(staged, matrix)
            staged.replace(path)
        return matrix, "新建缓存"
