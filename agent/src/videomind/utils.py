"""通用文本转换、模型 JSON 解析与均匀采样。"""

import json
from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=1)
def _converter():
    # 先处理台湾常见异体与词组（如“接著”），保留“著作”等原有用法。
    return OpenCC("tw2s")


def simplified(text):
    return _converter().convert(text) if not text.isascii() else text


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("需要 JSON 文本")  # noqa: TRY004 - 非法模型输出统一走校验重试
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].strip().removeprefix("json").strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")  # noqa: TRY004 - 保持模型输出解析异常一致
    return data


def sample(times, limit):
    if len(times) <= limit:
        return times
    if limit == 1:
        return [times[len(times) // 2]]
    return [times[round(i * (len(times) - 1) / (limit - 1))] for i in range(limit)]
