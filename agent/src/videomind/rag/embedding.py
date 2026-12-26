"""多语言 E5 的 ONNX 运行时。仅显式安装时联网。"""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

E5 = Path(".videomind/models/multilingual-e5-small")
E5_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
E5_FILES = {
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "onnx/model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
}


def ensure_model(download=False):
    folder, revision, files = E5, E5_REVISION, E5_FILES
    for name, digest in files.items():
        target = folder / Path(name).name
        if target.is_file() and sha256(target.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise ValueError(f"缺少完整的 {folder.name} 模型，请参考 README 安装向量模型")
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
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ensure_model()
        folder = E5
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=1)
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        batches = []
        for i in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[i : i + 16])
            inputs = {
                key: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                for key, attr in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            hidden = self.session.run(None, {x.name: inputs[x.name] for x in self.session.get_inputs()})[0]
            mask = inputs["attention_mask"][:, :, None].astype("float32")
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            batches.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.concatenate(batches)
