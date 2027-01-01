"""从用户明确给出的输出约束生成校验条件，不推断视频事实。"""
import re
from dataclasses import dataclass

_COUNT = r"([1-9]\d{0,3}|[一二两三四五六七八九十])"


def question_text(question):
    """仅解析自然语言部分。URL 中的编号和问号不能被当作题号或分隔符。"""
    return re.sub(r"https?://[^\s，。！？；、]+", " ", question, flags=re.IGNORECASE).strip()


def question_parts(question):
    """保留原问句的并列要求，不能把一个问句里的条件改成另一道题。"""
    return [p.strip() for p in re.split(r"[？?]+", question_text(question)) if p.strip()][:8]


def table_only_request(question):
    """只有纯整理请求可省去综合结论。"""
    return not re.search(
        r"比较|对比|区别|差异|建议|选择|总结|归纳|结论|共同点|推荐|哪[个种款].{0,6}更|分析|解释|原因|"
        r"\b(?:compare|recommend|summari[sz]e|difference|explain|choose|better)\b",question,re.IGNORECASE)


def period_labels(text):
    """仅识别用户明确要求覆盖的时间分区，标签和边界供检索与核验共用。"""
    for labels in (("前半段","后半段"),("上半段","下半段"),("前半部分","后半部分"),
                   ("开头","中间","结尾"),("firsthalf","secondhalf")):
        if all(label in text.casefold() for label in labels):
            return labels
    return ()


def _number(value):
    return int(value) if value.isdecimal() else "一二三四五六七八九十".index(value.replace("两", "二")) + 1


@dataclass(frozen=True)
class OutputLimits:
    chars: int = 0
    points: int = 0
    items: int = 0
    single: bool = False
    playback: bool = False
    duration: bool = False
    table: bool = False
    table_rows: int = 0
    toolbar: bool = False
    spatial: bool = False
    multiple: bool = False
    periods: tuple[str,...] = ()

    @classmethod
    def read(cls, question):
        question = question_text(question)
        text = re.sub(r"\s+", "", question)
        size = re.search(r"(?:不超过|至多|最多|少于等于|限)" + _COUNT + r"个?(?:汉字|字(?!节))", text)
        size = size or re.search(_COUNT + r"个?(?:汉字|字)(?:以内|之内)", text)
        points = re.search(_COUNT + r"(?:个|处|段)?(?:值得|适合|推荐|关键|回看|重看|的|重要|精彩|视频)*时间(?:点|段|戳)", text)
        items = re.search(r"(?:列出|给出|概括为|总结成|分成|给我|写出)" + _COUNT + r"(?:个要点|点建议|条建议|条要点|个步骤|点(?!钟)|条(?!件))", text)
        playback = bool(points or re.search(r"回看|重看|哪个时间段|给出时间戳|标明时间|标注时间|跳到哪里", text))
        return cls(
            periods=period_labels(text),
            chars=_number(size[1]) if size else 0,
            points=_number(points[1]) if points else 0,
            items=_number(items[1]) if items else 0,
            single=bool(re.search(r"一句话|只用一句|仅用一句", text)),
            playback=playback and not re.search(r"不要时间|不需要时间|不带时间", text),
            duration=bool(re.search(r"多久|多长时间|多少分钟|多少秒|几分钟|几小时", text)),
            multiple=(text.count("？") + text.count("?") >= 2 or bool(re.search(
                r"哪[两三四五几2-5][个条种项]|哪些.+[？?].+|分别|各自|哪些.{0,20}(?:不同|区别|差异)|逐项|逐一", text))
                or bool(re.search(r"(?:和|与|、|以及)[^，。！？\n]{1,24}呢[？?]?", text))),
            spatial=bool(re.search(
                r"相对位置|相对摆放|摆放|落点|哪一?侧|位置关系|(?:放在|倒入|落在).{0,14}(?:哪|位置|何处|什么地方)|"
                r"在.{1,12}(?:左边|右边|上方|下方|旁边|什么位置)|"
                r"\b(?:relative to|next to|left of|right of|where.{0,25}(?:place|put|land))\b",
                question, re.IGNORECASE)) and not re.search(r"回看位置|播放位置|默认放置位置|地理位置|交叉口|城市|省份|行政区|字段|代码", text),
            toolbar=bool(re.search(r"工具栏|功能区|选项卡|菜单栏|点击菜单|菜单上|ribbon|toolbar", text, re.IGNORECASE))
                    and not re.search(r"右键|上下文菜单|整[个张]屏幕|所有文字|全文|完整界面", text),
            table=bool(re.search(
            r"用(?:[一二三四五六七八九十0-9]+行)?表格|整理成(?:[一二三四五六七八九十0-9]+行)?表格|"
            r"以(?:[一二三四五六七八九十0-9]+行)?表格|表格形式|[一二三四五六七八九十0-9]+行表格", text)),
        table_rows=(_number(rows[1]) if (rows := re.search(_COUNT + r"行表格", text)) else 0),
        )

    def ranges(self, duration_ms):
        n = len(self.periods)
        if not n or not duration_ms or duration_ms<n:
            return []
        return [(label, i*duration_ms//n, (i+1)*duration_ms//n) for i,label in enumerate(self.periods)]

    def instruction(self):
        rules = []
        if self.chars:
            rules.append(f"仅给结论，含标点最多{self.chars}个字符，不加标题、解释或 Markdown 标记")
        if self.single:
            rules.append("只写一个完整句子，不要标题、项目符号或附言")
        if self.items:
            rules.append(f"恰好列出{self.items}项，每项独占一行，不加标题。视频回答每项单独一条 claim")
        if self.table:
            if self.table_rows:
                rules.append(f"正文用带分隔行的 Markdown 表格，数据行必须恰好{self.table_rows}行（表头与分隔行不计）")
            else:
                rules.append("正文用带分隔行的 Markdown 表格")
        if self.spatial:
            rules.append("明确目标、参照物及画面方向。区分接近、接触和放置完成；只说明可见关系，遮挡处不猜")
        if self.toolbar:
            rules.append("局部截图只证明可见区域。文字和动作分别引用，回看坐标由程序附加")
        if self.multiple:
            rules.append("先按原题列出每个对象、要求的数量和后续追问，逐项核对再回答。每项独立引用，保留有依据的部分。优先使用直接依据，区分现象、原因和后续内容。无法核实的项明确标注")
        if self.playback and self.duration:
            rules.append("回看位置由系统按引文附加。务必用 claims 回答其余具体问题，不能仅返回 location 或 locations")
        if self.duration:
            rules.append("说明用户问的实际用时，回看坐标不能代替持续时间")
        return "。".join(rules)

    def error(self, text):
        if self.chars and len(text.strip()) > self.chars:
            return f"正文超过{self.chars}字，请只保留核心答案"
        if self.single and len(re.split(r"[。！？!?]+|(?<!\d)\.(?=\s|$)|\n+", text.strip().rstrip("。！？!?."))) > 1:
            return "只允许一句话"
        if self.items and len([line for line in text.splitlines() if line.strip()]) != self.items:
            return f"请只列{self.items}项，每项一行"
        if self.table:
            rows = _table_rows(text)
            if rows is None:
                return "需要 Markdown 表格"
            if self.table_rows and rows != self.table_rows:
                return f"表格数据行应为{self.table_rows}行（表头与分隔行不计），当前{rows}行"
        return ""


_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")


def _table_rows(text):
    """返回第一个 Markdown 表格的数据行数；没有表格返回 None。"""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not _SEPARATOR.match(line):
            continue
        count = 0
        for row in lines[i + 1:]:
            stripped = row.strip()
            if not stripped.startswith("|") and "|" not in stripped:
                break
            if _SEPARATOR.match(stripped):
                continue
            if "|" in stripped:
                count += 1
        return count
    return None

def limits_for(ctx, question):
    """子题各自持有解析结果，禁止复用父题的字数或表格约束。"""
    request = getattr(ctx, "request", None)
    if request is not None and request.original == question:
        return request.limits
    return OutputLimits.read(question)
