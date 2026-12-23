"""本地判断追问范围和记忆优先级。历史信息始终只作为线索。"""

import re
from dataclasses import dataclass

from videomind.rag.tokenization import keywords, normalize

NUMBERS = "一二三四五六七八九十"
ORDINAL = re.compile(r"第\s*([1-9]\d?|[一二两三四五六七八九十])\s*(?:个|种|项|点|条|步|套|部分|方案|方法)")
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


def correction(question):
    """返回被质疑的轮次，0 表示最近一轮。疑问和转述不改写历史。"""
    q = question.strip()
    if re.search(r"[吗呢?？]|是不是|有没有|如果|假如|什么|怎么", q):
        return None
    ref = re.match(r"(?:纠正|更正|修正)\s*#([1-9]\d{0,17})(?=[\s:：，,])", q)
    if ref:
        return int(ref[1])
    if re.match(
        r"^(?:不对[，,。 ]*)?(?:你(?:刚才|刚刚|上次|上一轮)?(?:的回答|说的|说|答|讲的|讲)|刚才的回答|上一条回答)(?:有误|不对|错了|错啦|不准确|是错的)",
        q,
    ):
        return 0
    if re.match(r"^不对[，,。 ]+(?:正确|实际|应该|应当|其实|是|不是)", q):
        return 0
    if re.match(r"^(?:更正|纠正)(?:一下)?(?:上一条|上一个回答|刚才的回答)", q):
        return 0
    return None


def priority(question):
    if correction(question) is not None:
        return 4
    if re.search(r"重点|特别重要|请记住|一定要记住|需要复习|没搞懂|没看懂|我不懂", question):
        return 3
    if re.fullmatch(r"(好[的吧]?|谢谢|继续|明白了|嗯+|收到|ok)[！!。 ]*", question.strip(), re.I):
        return 0
    return 1


@dataclass(frozen=True)
class Intent:
    kind: str
    limit: int
    ordinal: int | None = None


def intent(question):
    if match := ORDINAL.search(question):
        return Intent("reference", 1, number(match[1]))
    if correction(question) is not None or re.search("纠正|改错|更正|说错|核对", question):
        return Intent("correction", 3)
    if re.search("没懂|不懂|没掌握|没理解|没弄懂|待复习|掌握了|学习进度|薄弱", question):
        return Intent("progress", 2)
    if re.search("复习|回顾|学过|以前|之前|上次", question):
        return Intent("review", 5)
    if re.search("刚才|上面|上一个|这一步|这个|那种|它|为什么呢|接着", question):
        return Intent("follow", 1)
    return Intent("topic", 3)


def score(query, question, answer, importance, days, rank, kind):
    """相关性主导，重要性和时间只调整候选的先后。"""
    text = normalize(question + " " + answer)
    keys = keywords(normalize(query))
    overlap = len(keys & keywords(text)) / max(len(keys), 1)
    exact = bool(query.strip()) and normalize(query) in text
    weight = 0.23 if kind == "correction" else 0.14
    decay = 1 / (1 + days / (30 if kind == "review" else 7))
    return 1 / (1 + rank / 4) + 0.65 * overlap + 0.4 * exact + weight * importance + 0.3 * decay
