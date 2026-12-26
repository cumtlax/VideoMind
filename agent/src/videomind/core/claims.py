import re
from decimal import Decimal
from unicodedata import normalize

from videomind.utils import simplified

TIME = re.compile(
    r"(\d+(?:\.\d+)?)\s*(毫秒|秒|分钟|小时|(?:ms|s|sec|seconds?|min|minutes?|hours?)(?![a-z]))",
    re.IGNORECASE,
)
FACTORS = {
    "毫秒": 1,
    "秒": 1000,
    "分钟": 60000,
    "小时": 3600000,
    "ms": 1,
    "s": 1000,
    "sec": 1000,
    "second": 1000,
    "seconds": 1000,
    "min": 60000,
    "minute": 60000,
    "minutes": 60000,
    "hour": 3600000,
    "hours": 3600000,
}


def values(text):
    return {Decimal(n) * FACTORS[u.lower()] for n, u in TIME.findall(simplified(text))}


def check_bindings(claims):
    """有多个不同时长时，要求模型明确给出可逐字定位的对象。"""
    timed = [c for c in claims if values(c["answer"])]
    if len({v for c in timed for v in values(c["answer"])}) <= 1:
        return
    for claim in timed:
        subject = claim.get("subject")
        if (
            not isinstance(subject, str)
            or not subject.strip()
            or simplified(subject) not in simplified(claim["answer"])
            or not re.search(r"[A-Za-z\u4e00-\u9fff]", subject)
            or simplified(subject) in FACTORS
        ):
            raise ValueError("不同时长的每个 claim 都需要 subject，且对象名应出现在回答中")
        if not any(
            simplified(subject) in simplified(s["quote"]) and values(s["quote"]) == values(claim["answer"])
            for s in claim["sources"]
        ):
            raise ValueError("对象和时长必须出现在同一条对应引文中")


def duration_object(text):
    """从常见中文时长问法和简短结论中提取对象。歧义句留给显式 subject 或审查器。"""
    text = simplified(text).strip()
    match = re.search(
        r"(?:过期时间|有效时间|超时时间|存活时间|有效期|时长|多久|多少秒|多少分钟|TTL)", text, re.IGNORECASE
    )
    if not match:
        match = TIME.search(text)
    if not match:
        return ""
    name = re.split(r"[，。！？,!?：:]", text[: match.start()])[-1].strip()
    name = re.sub(
        r"^(?:请问|请告诉我|这个|该|视频中|视频里|本例中|示例中|本例|这里|提到的|的|将|把|在|\s)+", "", name
    )
    name = re.sub(
        r"(?:的|为|是|设置|设定|设|持续|等于|大约|约|需要|应该|建议|保留|留|会|了|时间|\s)+$", "", name
    )
    name = re.sub(r"缓存(?:要|应该|需要)缓存$", "缓存", name)
    if name.isascii():
        return ""
    if not name or len(name) > 20 or re.search(r"分别|以及|和|与|它|多少|什么|多长|\d", name):
        return ""
    return name.replace("的", "")


def check_durations(data, question=""):
    """同一条时长结论必须有独立依据，不能借用其他结论的数值。"""
    durations = values(data["answer"])
    if not durations:
        return
    quotes = [s["quote"] for s in data["sources"]]
    if len(durations) > 1:
        raise ValueError("请按对象拆成独立 claims，每个时长只引用对应字幕或截图")
    cited = {v for quote in quotes for v in values(quote)}
    if cited != durations:
        raise ValueError("时长与引文不符，请重新检索原始数值及单位")
    subject = data.get("subject")
    if subject is not None:
        if not isinstance(subject, str) or not re.search(r"[A-Za-z\u4e00-\u9fff]", subject):
            raise ValueError("时长结论的 subject 必须是对象原名")
        subject = simplified(subject.strip())
        if subject in FACTORS or subject not in simplified(data["answer"]):
            raise ValueError("时长结论的 subject 必须出现在回答中")
    names = {s for s in (subject, duration_object(data["answer"]), duration_object(question)) if s}
    timed = [simplified(q).casefold() for q in quotes if values(q) == durations]
    if names and not any(
        all(name.casefold().replace("的", "") in q.replace("的", "") for name in names) for q in timed
    ):
        raise ValueError("问题或回答中的对象与时长必须有同一条引文支持，不能把其他对象的数值当作答案")


# 时长由 check_durations 按单位换算。视频编号、引用和时间坐标由证据元数据核对。
NUMBER = re.compile(r"(?<!\d)([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(\s*%)?")
LABEL = re.compile(
    r"\[(?:S|F)\d+(?:-\d+)*\]|(?:视频|video)\s*#?\s*\d+(?![\d.])|\b\d+:\d\d(?::\d\d)?(?:\.\d+)?",
    re.IGNORECASE,
)


def quantities(text):
    text = TIME.sub(" ", LABEL.sub(" ", normalize("NFKC", simplified(text)).replace("−", "-")))
    return {(Decimal(n.replace(",", "")), bool(percent)) for n, percent in NUMBER.findall(text)}


def check_numbers(answer, quotes):
    supported = set()
    for quote in quotes:
        supported.update(quantities(quote))
    if quantities(answer) - supported:
        raise ValueError("结论中的数字或百分比缺少对应引文，请核实数值或省略无法证实的数字")
