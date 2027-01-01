import re
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from unicodedata import normalize

from videomind.core.facts import ALIASES as _UNITS
from videomind.core.facts import MEASURE as _MEASURE
from videomind.core.facts import (
    bind_fact,
    cell_measure,
    check_attribution,
    measurements,
)
from videomind.video.boundaries import topic_span
from videomind.video.tables import tables

TIME = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:个\s*(?=小时))?(毫秒|秒|分钟|小时|(?:ms|s|sec|seconds?|min|minutes?|hours?)(?![a-z]))",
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


_COMPOUND_TIME = re.compile(r"(?<![\d.])(\d+)小时\s*([0-5]?\d)分(?:钟)?(?!\d)")


def _spoken_time(text):
    return re.sub(r"(?<![零一二三四五六七八九十百千万])([一二两三四五六七八九])(?=小时)",
                  lambda m: m[1].replace("两","二").translate(_CN_DIGITS), text)


def values(text):
    # 连写的小时和分钟是同一时长，不把同句不同对象的时间拆散再任意配对。
    total = {(Decimal(h)*60 + Decimal(m))*60000 for h,m in _COMPOUND_TIME.findall(text)}
    return total | {Decimal(n) * FACTORS[u.lower()] for n,u in TIME.findall(_COMPOUND_TIME.sub(" ",text))}


# 只把落在实际引用范围内、带明确位置标记的时间视为播放坐标。
POSITION = re.compile(
    r"(?<![\d.])(?:第\s*)?(?:(\d+)\s*分(?:钟)?\s*)?(\d+(?:\.\d+)?)\s*秒(?=附近|左右|时|处|前后)"
)


def without_positions(text, cues):
    def checked(match):
        t = int(match[1] or 0) * 60 + float(match[2])
        if any(c.start <= t <= c.end for c in cues):
            return " "
        raise ValueError("播放位置与引用片段不符，请省略定位时间或重新取证")

    return POSITION.sub(checked, text)


def check_bindings(claims):
    """有多个不同时长时，要求模型明确给出可逐字定位的对象。"""
    timed = [c for c in claims if values(c["answer"])]
    if len({v for c in timed for v in values(c["answer"])}) <= 1:
        return
    for claim in timed:
        if _stage_matches(claim):
            continue
        subject = claim.get("subject") or duration_object(claim["answer"])
        if (
            not isinstance(subject, str)
            or not subject.strip()
            or subject not in claim["answer"]
            or not re.search(r"[A-Za-z\u4e00-\u9fff]", subject)
            or subject in FACTORS
        ):
            raise ValueError("不同时长的每个 claim 都需要 subject，且对象名应出现在回答中")
        if not any(
            subject in text and values(text) == values(claim["answer"])
            for text in _duration_quotes(claim)
        ):
            raise ValueError("对象和时长必须出现在同一条对应引文中")


def duration_object(text):
    """从常见中文时长问法和简短结论中提取对象。歧义句留给显式 subject 或审查器。"""
    text = text.strip()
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


_STAGE_TIME = re.compile(r"(?:^|[，,；;。])([^，,；;。]{2,20})[,，](?:耗时|用时|需要|历时)"
                         r"(\d+(?:小时(?:\d+分钟?)?|分钟|秒))")


def stage_candidates(question, seen):
    """仅提取相邻口述间被切开的阶段与时长，交给与模型草稿相同的核验流程。"""
    if not re.search(r"多久|用时|耗时|时长|多少分钟", question):
        return []
    cues = sorted((c for c in seen.values() if c.id.startswith("S")), key=lambda c:c.start)
    candidates = []
    for a,b in pairwise(cues):
        if not 0 <= b.start - a.end <= 0.5 or not a.text.endswith(("，",",")):
            continue
        if not re.match(r"(?:耗时|用时|需要|历时)\d", b.text):
            continue
        matches = _STAGE_TIME.findall(a.text+b.text)
        if not matches or len(matches)>4:
            continue
        label = matches[0][0]
        if label not in question and not (re.search(r"\d+%$",label) and label[0] in question):
            continue
        candidates.extend({"answer":f"{stage}用时{duration}", "subject":stage.removeprefix("最终"),
                 "sources":[{"id":a.id},{"id":b.id}]}
                for stage,duration in matches if not values(stage))
    return candidates


def _stage_matches(claim):
    """同一连续口述中，阶段名和紧跟的用时可跨一句；禁止从无关引文拼接。"""
    def compact(text):
        return re.sub(r"\s+", "", normalize("NFKC", text))

    answer = compact(claim["answer"])
    for text in claim.get("continuous_quotes", ()):
        for label, duration in _STAGE_TIME.findall(compact(text)):
            label = label.removeprefix("最终")
            if len(label) < 2 or values(label) or label not in answer or values(duration) != values(answer):
                continue
            subject = claim.get("subject")
            if subject is None or (isinstance(subject,str) and compact(subject) == label):
                return True
    return False


def _duration_quotes(data):
    """只在本地校验时将列单位与对应单元格组合。原引文照常交给复核模型。"""
    for source in data["sources"]:
        quote = _spoken_time(source["quote"])
        yield quote
        if len(values(quote)) > 1:
            yield from re.split(r"[。！？；，,\n]", quote)
        if "|" in quote or "\t" in quote:
            for header, cells, _, _ in tables(quote):
                for label, cell in zip(header[1:], cells[1:], strict=True):
                    metric = cell_measure(label, cell)
                    if metric and metric[1] in FACTORS:
                        yield f"{cells[0]} {metric[0]}{metric[1]}"


def check_durations(data, question=""):
    """同一条时长结论必须有独立依据，不能借用其他结论的数值。"""
    durations = values(data["answer"])
    if not durations:
        return
    quotes = list(_duration_quotes(data))
    if len(durations) > 1:
        raise ValueError("请按对象拆成独立 claims，每个时长只引用对应字幕或截图")
    cited = {v for quote in quotes for v in values(quote)}
    if not durations.issubset(cited):
        raise ValueError("时长与引文不符，请重新检索原始数值及单位")
    subject = data.get("subject")
    if _stage_matches(data):
        return
    if subject is not None:
        if not isinstance(subject, str) or not re.search(r"[A-Za-z\u4e00-\u9fff]", subject):
            raise ValueError("时长结论的 subject 必须是对象原名")
        subject = subject.strip()
        if subject in FACTORS or subject not in data["answer"]:
            raise ValueError("时长结论的 subject 必须出现在回答中")
    # 问句前缀常包含整句条件或改写，不一定是对象名。可定位的原名才做硬绑定。
    names = {subject} if subject else set()
    for phrase in (duration_object(data["answer"]), duration_object(question)):
        if phrase and any(phrase.casefold() in q.casefold().replace("的", "") for q in quotes):
            names.add(phrase)
    timed = [
        clause.casefold()
        for quote in quotes
        for clause in ([quote] if values(quote) == durations else re.split(r"[。！？；，,\n]", quote))
        if values(clause) == durations
    ]
    if not timed:
        raise ValueError("时长与引用条件不清，请截取仅有对应时长的原句")
    if names and not any(
        all(name.casefold().replace("的", "") in q.replace("的", "") for name in names) for q in timed
    ):
        raise ValueError("问题或回答中的对象与时长必须有同一条引文支持，不能把其他对象的数值当作答案")


# 时长由 check_durations 按单位换算。视频编号、引用和时间坐标由证据元数据核对。
NUMBER = re.compile(r"(?<!\d)([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(\s*%)?(\s*[万亿](?!分之))?")
LABEL = re.compile(
    r"\[(?:S|F)\d+(?:-\d+)*\]|(?:视频|video)\s*#?\s*\d+(?![\d.])|\b\d+:\d\d(?::\d\d)?(?:\.\d+)?",
    re.IGNORECASE,
)


# 版本以字母代号和完整版本串为键，数字本身不能证明代号。
_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_MODEL = re.compile(
    r"(?<![a-z0-9])([a-z]{2,}(?:-[a-z]+)?)[-_]?(\d+(?:\.\d+)?)([a-z]*)(?![a-z0-9]|\.\d)",
    re.ASCII | re.IGNORECASE,
)


def _version_text(text):
    # 口述版本号只跟在专名或大写缩写后，普通英文的数量短语保持不变。
    raw=normalize("NFKC",text)
    return re.sub(r"\b([A-Z][A-Za-z]{1,})\s+(\d+(?:\.\d+)?|(?i:"+"|".join(_DIGITS)+r"))\b",
                  lambda m:m[1]+(str(_DIGITS.index(m[2].lower())) if m[2].isalpha() else m[2]),
                  raw, flags=re.ASCII)


def _versions(text):
    return {(family.lower(), n, suffix.lower())
            for family,n,suffix in _MODEL.findall(_version_text(text))}


_CN_DIGITS = str.maketrans("零一二三四五六七八九", "0123456789")
_CN_UNIT = re.compile(r"([零一二三四五六七八九])(?=\s*(?:[Dd维]|次\s*方))")
_LIST_NUMBER = re.compile(r"(?m)(^|\s)\d{1,2}\s*[.、)）]\s*(?!\d)")
# 算法/数学说明里的下标、递推式和复杂度记号不应被当作普通数量核对。
_MATH_INDEX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\[\]\n]{0,32}\])+")
_MATH_BIG_O = re.compile(r"\bO\s*\([^()\n]{1,24}\)")
_MATH_POLY = re.compile(r"\b[A-Za-z]\s*\(\s*[A-Za-z]\s*[+\-]\s*\d+\s*\)\s*/\s*\d+")
_MATH_ARITH = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]|M)\s*(?:[+\-*/]\s*(?:[A-Za-z]|M|\d+))+(?:\s*/\s*\d+)?"
)


def _math_mask(text):
    """去掉纯公式/代码记号，避免把 i+1、dp[i][j]=...+2、O(n²) 当作事实数字。"""
    text = normalize("NFKC", text)
    text = _MATH_POLY.sub(" M ", text)
    text = _MATH_INDEX.sub(" M ", text)
    text = _MATH_BIG_O.sub(" M ", text)
    text = re.sub(r"[=＝]\s*[^。；;，,\n]*M[^。；;，,\n]*", " M ", text)
    return _MATH_ARITH.sub(" M ", text)


_SPELLED_RANGE = re.compile(
    rf"(?<![\w-])({'|'.join(_DIGITS)})\s+to\s+({'|'.join(_DIGITS)})"
    r"(?=\s+(?:degrees?|meters?|centimeters?|kilograms?|grams?)\b)", re.IGNORECASE
)


def quantities(text):
    raw = _spoken_specs(normalize("NFKC", text)).replace("−", "-")
    # ASR 的中文负号与公式中的减号等价，不允许负数为同值正数作证。
    raw = re.sub(r"负\s*([零一二三四五六七八九])(?![零一二三四五六七八九十百千万亿])",
                 lambda m: "-" + m[1].translate(_CN_DIGITS), raw)
    raw = re.sub(r"负\s*(?=\d)", "-", raw)
    raw = _SPELLED_RANGE.sub(
        lambda m: f"{_DIGITS.index(m[1].lower())} to {_DIGITS.index(m[2].lower())}", raw
    )
    raw = _LIST_NUMBER.sub(r"\1", raw)
    raw = _CN_UNIT.sub(lambda m: m.group(1).translate(_CN_DIGITS), raw)
    text = TIME.sub(" ", _COMPOUND_TIME.sub(" ", LABEL.sub(" ", raw)))
    units = {"": 1, "万": 10000, "亿": 100000000}
    return {
        (Decimal(n.replace(",", "")) * units[scale.strip()], bool(percent))
        for n, percent, scale in NUMBER.findall(_MODEL.sub(" ", text))
    }


# 保留尺度后缀与小数点，允许口述中的版本号和尺度连写。
TECH = re.compile(r"(?<![\da-z.])(\d+(?:\.\d+)?)(?:[\s_-]+(\d+(?:\.\d+)?))?\s*([bmk])(?![a-z0-9])",re.IGNORECASE)


def _spoken_specs(text):
    return re.sub(r"(?<![零一二三四五六七八九十百千万])([零一二三四五六七八九])(?:点([零一二三四五六七八九]+))?(?=\s*[bBmMkK](?![a-zA-Z]))",
                  lambda m: m[1].translate(_CN_DIGITS) + ("." + m[2].translate(_CN_DIGITS) if m[2] else ""), text)


def _tech_tokens(text):
    text = _spoken_specs(normalize("NFKC",text))
    # 单独保留带尺度的量，不放宽版本号、其他数量或不同单位之间的匹配。
    text = re.sub(r"(?i)(?<![a-z0-9])([a-z]{2,})(?=\d+[-_]\d+(?:\.\d+)?[bmk]\b)",r"\1 ",text,flags=re.ASCII)
    sizes = set()
    def strip(match):
        a,b,u=match.groups()
        sizes.add((a+(b or ""),u.lower()))
        return " "
    return TECH.sub(strip,text), sizes


def check_numbers(answer, quotes):
    quotes=list(quotes)
    clean_answer, sizes = _tech_tokens(answer)
    clean_quotes, supported_sizes=[],set()
    for quote in quotes:
        cleaned, found = _tech_tokens(quote)
        clean_quotes.append(cleaned)
        supported_sizes.update(found)
    for number,unit in sizes:
        if (number,unit) not in supported_sizes and not (
            unit=="b" and "." in number and any(u==unit and x.endswith(number) and x[:-len(number)].isdigit()
                                              for x,u in supported_sizes)):
            raise ValueError("型号或参数量与引文不一致，请核对型号及数字")
    versions=set().union(*(_versions(q) for q in clean_quotes))
    if _versions(clean_answer) - versions:
        raise ValueError("模型版本与引文不符，请核对型号")
    supported = set()
    for quote in clean_quotes:
        supported.update(quantities(_math_mask(_version_text(quote))))
    if quantities(_math_mask(_version_text(clean_answer))) - supported:
        raise ValueError("结论中的数字或百分比缺少对应引文，请核实数值或省略无法证实的数字")


def clean_answer(text):
    """清理模型正文里的引用标记。转写原始值仍用于逐字核验。"""
    text = re.sub(r"(?m)^\s*\[(?:S|F)\d+(?:-\d+)*\][ \t]*\d+:\d+:\d+.*$", "", text)
    text = re.sub(r"\[(?:S|F)\d+(?:-\d+)*\]", "", text)
    text = re.sub(r"[（(]\s*S\d{4,}(?:\s*[,，、]\s*S\d{4,})*\s*[）)]", "", text)
    text = re.sub(
        r"https?://(?:www\.)?(?:bilibili\.com/video/|youtube\.com/watch\?|youtu\.be/)\S+",
        "",
        text,
    )
    return text.strip()


def grounded_claim(claim, seen):
    # 帧的文字来自阿里云视觉工具，不能让回答模型自己填入引文。
    refs = [
        {
            "id": s["id"],
            "quote": seen[s["id"]].text if s["id"].startswith("F") else s["quote"],
        }
        for s in claim["sources"]
    ]
    cues = [seen[ref["id"]] for ref in refs]
    continuous = []
    previous = None
    for ref in sorted(refs, key=lambda s:seen[s["id"]].start):
        cue = seen[ref["id"]]
        if ref["id"].startswith("F") or ref["quote"] != cue.text or "|" in cue.text:
            previous = None
            continue
        if previous and 0 <= cue.start - previous.end <= 0.5 and previous.text.endswith(("，",",")):
            continuous.append(previous.text + cue.text)
        else:
            continuous.append(cue.text)
        previous = cue
    return dict(claim, sources=refs, continuous_quotes=continuous, answer=without_positions(claim["answer"], cues))


# 只对明确的表格行做确定性校验。普通叙述仍走通用数字检查和独立语义核验。
def _table_numbers(claim, seen, question):
    answer = normalize("NFKC", claim["answer"])
    if not re.search(r"\d", answer):
        return answer
    rows = []
    for ref in claim["sources"]:
        text = seen[ref["id"]].text
        if "|" not in text and "\t" not in text:
            continue
        lines = text.splitlines()
        for header, cells, head, _ in tables(text):
            # 同屏多张表可能标题不同，第一列却都是同一对象。
            title = next((line.strip() for line in reversed(lines[max(0,head-9):head]) if "《" in line), "")
            group = re.search(r"《([^》]+)》", title)
            name = cells[0].strip("《》 ")
            if not name or name.isdecimal():
                continue
            rows.append((name, header, cells, ref["quote"], group[1] if group else ""))
    if not rows:
        return answer

    def mentioned(name, body):
        pattern = re.escape(name)
        if name.isascii():
            pattern = r"(?<![a-z0-9])" + pattern + r"(?![a-z0-9])"
        return bool(re.search(pattern, body, re.IGNORECASE))

    groups = {r[4] for r in rows if r[4]}
    active = {g for g in groups if g in answer} or {g for g in groups if g in question}
    if groups and any(g in question for g in groups) and not active.intersection(g for g in groups if g in question):
        raise ValueError("表格标题与问题中的测试场景不一致")
    if len(groups) > 1 and len(active) != 1 and _MEASURE.search(answer):
        raise ValueError("同时引用多张表时请逐条明确表格标题与对应对象")
    names = {r[0] for r in rows}

    def named_rows(body):
        body = re.sub(r"\s+", "", normalize("NFKC", body))
        matches = set()
        for name in names:
            full = re.sub(r"\s+", "", normalize("NFKC", name))
            base = re.sub(r"\([^()]+\)$", "", full)
            # 括号内的条件只在行名唯一时允许省略。
            if mentioned(full, body) or (base and "(" not in body and mentioned(base, body)):
                matches.add(name)
        return matches

    targets = named_rows(answer) or named_rows(question)
    targets = {n for n in targets if not any(n != other and n in other for other in targets)}
    if not targets and len(names) == 1:
        targets = names
    if len(targets) != 1:
        if _MEASURE.search(answer):
            raise ValueError("表格数值需要逐个对象拆分 claims，每条写明对应行的对象名")
        return answer
    target, = targets
    subject = claim.get("subject")
    if subject and (not isinstance(subject, str) or subject not in answer):
        raise ValueError("表格对象名必须出现在本条结论中")
    cells_for_target = []
    other_numbers = set()
    for name, header, cells, quote, group in rows:
        matches = name == target and (not active or group in active)
        for label, cell in zip(header[1:], cells[1:], strict=True):
            if matches and cell and cell in quote and (name in quote or len(names)==1):
                cells_for_target.append((label, cell))
            elif not matches:
                other_numbers.update(quantities(cell))
    own = set().union(*(quantities(c) for _, c in cells_for_target))
    metrics = [(re.split(r"[(（/]", label)[0].strip(), m) for label, cell in cells_for_target
               if (m := cell_measure(label, cell))]

    def checked(match):
        value, unit = Decimal(match[1]), _UNITS[match[2].lower()]
        clause = re.split(r"[，,。；;\n]", answer[:match.start()])[-1]
        named = [m for label, m in metrics if len(label) >= 2 and label in clause]
        if not named:
            named = [m for label,m in metrics if len(label)>=2 and label in question]
        measures = named or [m for _, m in metrics]
        supported = [v for v, u in measures if u == unit]
        if unit == "w":
            # 只允许从同一对象的毫瓦格换算，按回答的小数位四舍五入。
            precision = Decimal(1).scaleb(value.as_tuple().exponent)
            supported.extend((v / 1000).quantize(precision, rounding=ROUND_HALF_UP)
                             for v, u in measures if u == "mw" and precision <= Decimal("0.01"))
        if unit in FACTORS and any(u in FACTORS for _, u in measures):
            if not any(value * FACTORS[unit] == v * FACTORS[u] for v, u in measures if u in FACTORS):
                raise ValueError("表格时长与对象所在行不符")
            return " "
        if not supported:
            if named or any(value == v and unit != u for v, u in measures):
                raise ValueError("表格数值单位与对应列不符，请核对表头")
            return match[0]
        if value not in supported:
            raise ValueError("表格数值与对象所在行或指标列不符，请逐行对照表头和单位")
        return " "

    remaining = _MEASURE.sub(checked, answer)
    if quantities(remaining.replace(target, "")) & (other_numbers - own):
        raise ValueError("数字来自表格其他对象，请逐行引用")
    return remaining


def _check_attribution(claim, seen, question):
    answer = claim["answer"]
    if not measurements(answer):
        return
    speech = sorted((round(c.start*1000), c.text) for k,c in seen.items() if not k.startswith("F"))
    window = topic_span(question, speech)
    if window and any(not window[0] <= round(seen[r["id"]].start*1000) < window[1] for r in claim["sources"]):
        raise ValueError("引用超出指定主题区间，不能借用另一场景的测量结果")
    check_attribution(answer, claim["sources"], seen)


def validate_claim(data, seen, question, *, experiment_question=None):
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise ValueError("缺少来源列表")  # noqa: TRY004 - 模型返回的 JSON 格式不符合约定
    if not data["sources"]:
        return "当前证据不足，无法确认。"
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("缺少回答")
    answer = clean_answer(answer)
    if not answer:
        raise ValueError("缺少回答正文")
    for item in data["sources"]:
        if not isinstance(item, dict):
            raise ValueError("来源格式错误")  # noqa: TRY004 - 同上
        key, quote = item.get("id"), item.get("quote", "")
        if not isinstance(key, str) or key not in seen or not isinstance(quote, str):
            raise ValueError("引用未知证据")
        source = seen[key]
        if key.startswith("F"):
            if quote:
                raise ValueError("图片引用请留空 quote")
        else:
            if not quote.strip() or quote not in source.text:
                raise ValueError("引文与字幕不符")
            literal = re.escape(quote.strip())
            if quote.strip()[0].isdigit():
                literal = r"(?<!\d)(?<!\d[.,])" + literal
            if quote.strip()[-1].isdigit():
                literal += r"(?!\d|[.,]\d)"
            if not re.search(literal, source.text):
                raise ValueError("引文截断了原始数字")
    grounded = grounded_claim(data, seen)
    if data.get("value") is not None:
        from videomind.video.media import Cue
        cited = [Cue(r["id"],seen[r["id"]].start,seen[r["id"]].end,r["quote"]) for r in grounded["sources"]]
        bind_fact(dict(data,field=data.get("attribute",""),text=answer),cited)
    _check_attribution(grounded, seen, experiment_question or question)
    check_numbers(_table_numbers(grounded, seen, question), [r["quote"] for r in grounded["sources"]])
    check_durations(grounded, question)
    return answer


def approved_indices(keep, count, *, subset=False):
    """模型序号从 1 开始；拒绝布尔值、重复、越界以及伪装成部分结果的全选。"""
    if (not isinstance(keep, list) or not all(type(i) is int and 1 <= i <= count for i in keep)
            or len(set(keep)) != len(keep) or (subset and not 0 < len(keep) < count)):
        raise ValueError("部分核验序号无效")
    return tuple(sorted(i - 1 for i in keep))


def checked_claims(claims, seen, question, *, allow_subset=False):
    """单次校验每项引用与数值，再检查跨项时长绑定。仅单片独立事实允许保留子集。"""
    if not isinstance(claims, list) or not 1 <= len(claims) <= 12:
        raise ValueError("需要 1 到 12 条独立结论")
    accepted = []
    for n, claim in enumerate(claims, 1):
        try:
            if not isinstance(claim, dict) or not claim.get("sources"):
                raise ValueError("每条结论都需要自己的来源")
            answer = validate_claim(claim, seen, question if allow_subset or len(claims)==1 else "",
                                    experiment_question=question)
        except ValueError as exc:
            if allow_subset and len(claims) > 1:
                continue
            if len(claims) == 1:
                raise
            raise ValueError(f"第 {n} 条结论：{exc}。补齐该条的直接依据，或删除该条，保留其他有依据的结论") from exc
        accepted.append((claim, answer))
    if not accepted:
        raise ValueError("所有结论均缺少有效的本轮来源，请重新核实")
    try:
        check_bindings([grounded_claim(c, seen) for c,_ in accepted])
    except ValueError:
        remaining = [(c,a) for c,a in accepted if not values(a)]
        if not allow_subset or not remaining:
            raise
        accepted = remaining
    return combine_claims(accepted)


def combine_claims(accepted):
    return "\n".join(a for _,a in accepted), {
        "claims": [c for c,_ in accepted],
        "sources": [r for c,_ in accepted for r in c["sources"]],
    }


def validate(data, seen, *, question=""):
    if "claims" not in data:
        return validate_claim(data, seen, question), data
    return checked_claims(data["claims"], seen, question)
