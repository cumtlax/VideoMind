"""从原句和表格中绑定数值事实。单位用于判等，不根据领域猜测有效范围。"""

import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from unicodedata import normalize

from videomind.video.tables import tables

ALIASES = {
    "瓦": "w",
    "毫瓦": "mw",
    "千瓦": "kw",
    "瓦时": "wh",
    "瓦时每升": "wh/l",
    "瓦时/升": "wh/l",
    "毫安时": "mah",
    "帧": "fps",
    "帧/秒": "fps",
    "摄氏度": "°c",
    "℃": "°c",
    "华氏度": "°f",
    "尼特": "nit",
    "nits": "nit",
    "赫兹": "hz",
    "毫米": "mm",
    "厘米": "cm",
    "米": "m",
    "公里": "km",
    "千米": "km",
    "公斤": "kg",
    "千克": "kg",
    "克": "g",
    "毫克": "mg",
    "毫升": "ml",
    "升": "l",
    "毫秒": "ms",
    "毫秒钟": "ms",
    "元": "元",
    "万元": "万元",
    "秒": "秒",
    "分钟": "分钟",
    "小时": "小时",
    "%": "%",
    "吨": "t",
    "兆帕": "mpa",
    "帕": "pa",
}
ALIASES.update(
    {
        u: u
        for u in (
            *ALIASES.values(),
            "gb",
            "mb",
            "tb",
            "p",
            "k",
            "km/h",
            "kwh",
            "kpa",
            "rpm",
        )
    }
)
_UNIT = "|".join(re.escape(u) for u in sorted(ALIASES, key=len, reverse=True))
_NUM = r"-?\d+(?:\.\d+)?"
MEASURE = re.compile(rf"(?<![\d.])({_NUM})\s*({_UNIT})(?![a-z])", re.IGNORECASE)
_PAIR = re.compile(
    rf"([\w-]+)(?:和|与|、)([\w-]+)分别(?:来到|达到|为|是|约为)?\s*({_NUM})\s*"
    rf"({_UNIT})?\s*(?:和|与|、)\s*({_NUM})\s*({_UNIT})(?![a-z])",
    re.IGNORECASE,
)


def normalized(text):
    return normalize("NFKC", text).replace("−", "-").casefold()


def measurements(text):
    return {
        (Decimal(n), ALIASES[u.casefold()])
        for n, u in MEASURE.findall(normalized(text))
    }


def requested_units(question):
    return {
        ALIASES[m.group(1).casefold()]
        for m in re.finditer(
            rf"(?:多少|几|单位[为是]?|按)\s*({_UNIT})(?![a-z])", normalized(question)
        )
    }


@dataclass(frozen=True)
class Fact:
    subject: str
    attribute: str
    value: Decimal
    unit: str
    condition: str
    source_id: str
    timestamp: float

    def evidence(self):
        return {**asdict(self), "value": str(self.value)}


def paired(cue, text=None):
    """仅解析显式的顺序对应，绝不按数值大小匹配对象。"""
    for match in _PAIR.finditer(normalized(cue.text if text is None else text)):
        a, b, x, u, y, w = match.groups()
        yield (
            Fact(a, "", Decimal(x), ALIASES[u or w], "", cue.id, cue.start),
            Fact(b, "", Decimal(y), ALIASES[w], "", cue.id, cue.start),
        )


def needs_confirmation(cue):
    """仅对共享单位、精度相同且比例接近或超过一个数量级的并列小数提示复核。"""
    for match in _PAIR.finditer(normalized(cue.text)):
        _, _, x, first_unit, y, _ = match.groups()
        if first_unit or "." not in x or "." not in y:
            continue
        a, b = Decimal(x), Decimal(y)
        if (
            a * b > 0
            and a.as_tuple().exponent == b.as_tuple().exponent
            and round(max(abs(a), abs(b)) / min(abs(a), abs(b))) >= 10
        ):
            return True
    return False


def check_attribution(answer, sources, seen):
    measures = measurements(answer)
    if not measures:
        return
    if not any("|" in ref["quote"] or "\t" in ref["quote"] for ref in sources):
        cited = set().union(*(measurements(ref["quote"]) for ref in sources))
        for value, unit in measures:
            if (value, unit) not in cited and any(n == value for n, _ in cited):
                raise ValueError("相同数字对应不同单位，请核对引文")
    body = normalized(answer)
    for ref in sources:
        cue = seen[ref["id"]]
        if cue.id.startswith("F") or "|" in cue.text:
            continue
        # 直接陈述中不能把另一对象的同单位测量值移到本对象上。
        for clause in re.split(r"[,，;；。\n]", normalized(ref["quote"])):
            match = re.fullmatch(
                r"([\w-]{1,30}?)(?:为|是|达到|等于|:|=)\s*("
                + _NUM
                + r")\s*("
                + _UNIT
                + r")",
                clause.strip(),
            )
            if not match:
                continue
            label, value, unit = match.groups()
            if label not in body:
                continue
            for part in re.split(r"[,，;；。\n]", body):
                same = {n for n, u in measurements(part) if u == ALIASES[unit]}
                if label in part and same and Decimal(value) not in same:
                    raise ValueError("数值与来源中该对象的指标不一致")
        for pair in paired(cue):
            for fact in pair:
                if fact.subject not in body:
                    continue
                related = [
                    part
                    for part in re.split(r"[,，;；。\n]", body)
                    if fact.subject in part
                ]
                values = {
                    n
                    for part in related
                    for n, u in measurements(part)
                    if u == fact.unit
                }
                if (values and fact.value not in values) or any(
                    f.subject == fact.subject
                    and f.unit == fact.unit
                    and f.value != fact.value
                    for group in paired(cue, body)
                    for f in group
                ):
                    raise ValueError("数值与原文并列对象不符，请逐项核对")
                if (
                    fact.value in values
                    and len(values) == 1
                    and not re.search(
                        r"疑似|待核|不确定|可能有误|转写为|uncertain|unconfirmed", body
                    )
                    and needs_confirmation(cue)
                    and abs(fact.value) > min(abs(f.value) for f in pair)
                    and not any(
                        r["id"] != cue.id
                        and fact.subject in normalized(r["quote"])
                        and (fact.value, fact.unit) in measurements(r["quote"])
                        for r in sources
                    )
                ):
                    raise ValueError(
                        "同组数值差异较大，请核对独立来源或标明转写存在疑问"
                    )


def cell_measure(label, cell):
    value = normalized(cell).strip()
    if match := MEASURE.fullmatch(value):
        return Decimal(match[1]), ALIASES[match[2]]
    if not re.fullmatch(_NUM, value):
        return None
    units = {
        ALIASES[u]
        for u in re.findall(rf"(?<![a-z])({_UNIT})(?![a-z])", normalized(label))
    }
    if len(units) == 1:
        return Decimal(value), units.pop()
    if not units and "帧率" in label:
        return Decimal(value), "fps"
    return None


def table_facts(cue):
    """表头、对象、条件和单元格来自同一张表。"""
    lines = cue.text.splitlines()
    for header, cells, head, _ in tables(cue.text):
        titles = re.findall(r"《([^》]+)》", "\n".join(lines[max(0, head - 9) : head]))
        condition = titles[-1] if titles else ""
        for label, cell in zip(header[1:], cells[1:], strict=True):
            metric = cell_measure(label, cell)
            if not metric:
                continue
            n, unit = metric
            yield (
                Fact(
                    cells[0],
                    label,
                    n,
                    unit,
                    condition,
                    cue.id,
                    cue.start,
                ),
                head,
                cell,
            )


def table_candidates(question, seen):
    """只提供明确点名的单个指标，多个表格或字段歧义时交给模型核对。"""
    matches = []
    for key, cue in seen.items():
        if not key.startswith("F"):
            continue
        for fact, head, cell in table_facts(cue):
            label = re.split(r"[(（]", fact.attribute)[0].strip()
            if fact.condition and fact.condition not in question:
                continue
            if label in question or len(label) >= 2 and label[-2:] in question:
                matches.append((fact, head, cell))
    if (
        not 2 <= len(matches) <= 12
        or len({(f.source_id, h, f.attribute) for f, h, _ in matches}) != 1
    ):
        return []
    names = [f.subject for f, _, _ in matches]
    if not all(names) or len(set(names)) != len(names):
        return []
    return [
        {
            "answer": f"{f.subject} {f.attribute}：{cell}",
            "sources": [{"id": f.source_id}],
        }
        for f, _, cell in matches
    ]


def bind_fact(row, cues):
    """仅在同一原句内绑定显式字段，来源编号与时间从本轮可见证据生成。"""
    if "value" not in row or row["value"] is None:
        return None
    subject, attribute, condition = (
        row.get(k, "") for k in ("subject", "attribute", "condition")
    )
    if not all(
        isinstance(t, str) and len(t) <= 100 for t in (subject, attribute, condition)
    ):
        raise ValueError("对象、指标、条件格式不正确")
    unit = row.get("unit")
    number = str(row["value"])
    if not isinstance(unit, str) or not re.fullmatch(_NUM, number):
        raise ValueError("请保留原始数值和单位")
    unit = ALIASES.get(normalized(unit.strip()), normalized(unit.strip()))
    value = Decimal(number)

    def compact(text):
        return re.sub(r"\s+", "", normalized(text))

    def matches(text):
        if unit in ALIASES.values():
            return (value, unit) in measurements(text)
        if not re.fullmatch(r"[\w%°/]{0,16}", unit):
            return False
        return bool(
            re.search(
                r"(?<![\d.])"
                + re.escape(number)
                + r"(?![\d.])\s*"
                + re.escape(unit)
                + r"(?![a-z])",
                normalized(text),
            )
        )

    if not matches(row["text"]) or any(
        compact(t) not in compact(row["text"]) for t in (subject, condition)
    ):
        raise ValueError("结构化指标与陈述不一致")
    for cue in cues:
        if "|" in cue.text or "\t" in cue.text:
            matches_in_table = [
                fact
                for fact, _, _ in table_facts(cue)
                if compact(fact.subject) == compact(subject)
                and attribute
                and compact(attribute) in compact(fact.attribute)
                and (
                    not condition
                    or compact(condition)
                    in compact(fact.condition + " " + fact.subject)
                )
            ]
            if len(matches_in_table) == 1 and (
                matches_in_table[0].value,
                matches_in_table[0].unit,
            ) == (value, unit):
                return matches_in_table[0]
            continue
        for clause in re.split(r"[，,。；;\n]|(?<!\d)\.\s+", cue.text):
            if matches(clause) and all(
                compact(t) in compact(clause) for t in (subject, attribute, condition)
            ):
                if len(measurements(clause)) > 1:
                    raise ValueError("同句有多个测量值，需拆成能独立定位的原句")
                return Fact(
                    subject,
                    attribute or row["field"],
                    value,
                    unit,
                    condition,
                    cue.id,
                    cue.start,
                )
    raise ValueError("数值、对象、条件无法共同定位，需拆分或改为带原句的定性描述")
