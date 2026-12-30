"""中英文标签、模型 JSON 解析与均匀采样。"""

import json
import re


def english(text):
    """仅为程序生成的标签选择语言，正文语言由模型结合用户要求决定。"""
    return bool(re.search(r"[A-Za-z]", text)) and not re.search(r"[\u3400-\u9fff]", text)


def parse(raw, *, singleton=False):
    if not isinstance(raw, str):
        raise ValueError("需要 JSON 文本")  # noqa: TRY004 - 非法模型输出统一走校验重试
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].strip().removeprefix("json").strip()
    data = json.loads(raw)
    if singleton and isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")  # noqa: TRY004 - 保持模型输出解析异常一致
    return data


def sample(times, limit):
    if len(times) <= limit:
        return times
    if limit == 1:
        return [times[len(times) // 2]]
    return [times[round(i * (len(times) - 1) / (limit - 1))] for i in range(limit)]
