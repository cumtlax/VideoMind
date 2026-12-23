"""本地判断追问范围和记忆优先级。历史信息始终只作为线索。"""

import re
from dataclasses import dataclass

from videomind.rag.tokenization import keywords, normalize

NUMBERS = "一二三四五六七八九十"
ITEM = re.compile(
    r"(?:第\s*(?P<word>[1-9]\d?|[一二两三四五六七八九十])\s*(?:个|种|项|点|条|步|套|部分|方案|方法)"
    r"|(?:^|(?<=[\n。！？；]))[ \t]*(?:[-*#]+\s*)?(?P<num>[1-9]\d?|[一二三四五六七八九十])[、.．)）](?!\d))"
)


def number(word):
    return int(word) if word.isdigit() else NUMBERS.index(word.replace("两", "二")) + 1


def referenced_item(text, ordinal):
    markers = list(ITEM.finditer(text))
    for i, match in enumerate(markers):
        if number(match["word"] or match["num"]) == ordinal:
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            return text[match.start() : end].strip()
    return ""


@dataclass(frozen=True)
class Intent:
    kind: str
    limit: int
    ordinal: int | None = None


def intent(kind="topic", ordinal=None):
    return Intent(kind, {"reference": 1, "follow": 1, "review": 5, "progress": 2}.get(kind, 3), ordinal)


def score(query, question, answer, importance, days, rank, kind):
    """相关性主导，重要性和时间只调整候选的先后。"""
    text = normalize(question + " " + answer)
    keys = keywords(normalize(query))
    overlap = len(keys & keywords(text)) / max(len(keys), 1)
    exact = bool(query.strip()) and normalize(query) in text
    weight = 0.23 if kind == "correction" else 0.14
    decay = 1 / (1 + days / (30 if kind == "review" else 7))
    return 1 / (1 + rank / 4) + 0.65 * overlap + 0.4 * exact + weight * importance + 0.3 * decay
