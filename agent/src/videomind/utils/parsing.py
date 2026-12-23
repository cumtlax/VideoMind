import json


def parse(raw):
    if not isinstance(raw, str):
        raise ValueError("需要 JSON 文本")
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].strip().removeprefix("json").strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    return data
