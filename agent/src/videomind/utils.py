"""中英文标签、模型 JSON 解析、引用清理与均匀采样。"""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory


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


_REF_SPAN = r"[SF]\d{4,}(?:\s*[-–—~～至到]\s*[SF]\d{4,})?"
_REF_MARKS = re.compile(
    rf"[（(]\s*{_REF_SPAN}(?:\s*[,，、]\s*{_REF_SPAN})*\s*[）)]"
    rf"|\[\s*{_REF_SPAN}(?:\s*[,，、]\s*{_REF_SPAN})*\s*\]"
)


def strip_references(text):
    """移除正文中括号包裹的内部来源编号，如（S0009–S0010）、[S0001, S0002]。"""
    return _REF_MARKS.sub("", text)


def atomic_write(path, text):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(text, encoding="utf-8", newline="\n")
        staged.replace(path)
