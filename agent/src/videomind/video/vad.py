"""用 Silero VAD 检查音频块，检测不可用时保留云端转写路径。"""

import io
import logging
import zipfile
from functools import lru_cache
from hashlib import sha256

import httpx
import numpy as np

from videomind.storage import cache

# Silero VAD v6.2 (MIT)。只提取并校验 ONNX 权重，不安装或执行 wheel 中的 Python 代码。
URL = "https://files.pythonhosted.org/packages/9e/76/12cbd574562511a8914731436b6c584112186bb6bf149e9f952af4940146/silero_vad-6.2.0-py3-none-any.whl"
CHECKSUM = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    with cache.lock("silero-vad"):
        path = cache.ROOT / "models" / "silero-vad-6.2.onnx"
        if not cache.safe(path):
            raise ValueError("无效 VAD 缓存路径")
        model = path.read_bytes() if path.is_file() else b""
        if sha256(model).hexdigest() != CHECKSUM:
            response = httpx.get(URL, timeout=15)
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                model = archive.read("silero_vad/data/silero_vad.onnx")
            if sha256(model).hexdigest() != CHECKSUM:
                raise ValueError("VAD 模型校验失败")
            path.write_bytes(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        model, sess_options=options, providers=["CPUExecutionProvider"]
    )


def no_speech(pcm, rate):
    """仅在所有 32ms 帧均低于保守阈值时认定无语音。任何异常或不确定结果都继续报错。"""
    if rate != 16000 or len(pcm) < 1024:
        return False
    # 长环境音中偶发的弱响应不足以判定有人声。短音频保留原有的严格阈值。
    threshold = 0.25 if len(pcm) >= 2 * rate * 10 else 0.15
    try:
        session = _session()
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        padded = np.pad(audio, (64, 512))
        state = np.zeros((2, 1, 128), dtype=np.float32)
        for i in range(0, len(audio), 512):
            probability, state = session.run(
                None,
                {
                    "input": padded[None, i : i + 576],
                    "state": state,
                    "sr": np.array(rate, dtype=np.int64),
                },
            )
            if not 0 <= probability.item() < threshold:
                return False
        return True
    except Exception as exc:  # noqa: BLE001 - 不能因检测器不可用就把语音当作静音
        logging.getLogger(__name__).warning(
            "语音活动检测不可用（%s）", type(exc).__name__
        )
        return False
