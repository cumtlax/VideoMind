"""从用户明确给出的输出约束生成校验条件，不推断视频事实。"""
import re
from dataclasses import dataclass

_COUNT = r"([1-9]\d{0,3}|[一二两三四五六七八九十])"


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
    toolbar: bool = False
    multiple: bool = False

    @classmethod
    def read(cls, question):
        text = re.sub(r"\s+", "", question)
        size = re.search(r"(?:不超过|至多|最多|少于等于|限)" + _COUNT + r"个?(?:汉字|字(?!节))", text)
        size = size or re.search(_COUNT + r"个?(?:汉字|字)(?:以内|之内)", text)
        points = re.search(_COUNT + r"(?:个|处|段)?(?:值得|适合|推荐|关键|回看|重看|的|重要|精彩|视频)*时间(?:点|段|戳)", text)
        items = re.search(r"(?:列出|给出|概括为|总结成|分成|给我|写出)" + _COUNT + r"(?:个要点|点建议|条建议|条要点|个步骤|点(?!钟)|条(?!件))", text)
        playback = bool(points or re.search(r"回看|重看|哪个时间段|给出时间戳|标明时间|标注时间|跳到哪里", text))
        return cls(
            chars=_number(size[1]) if size else 0,
            points=_number(points[1]) if points else 0,
            items=_number(items[1]) if items else 0,
            single=bool(re.search(r"一句话|只用一句|仅用一句", text)),
            playback=playback and not re.search(r"不要时间|不需要时间|不带时间", text),
            duration=bool(re.search(r"多久|多长时间|多少分钟|多少秒|几分钟|几小时", text)),
            multiple=(text.count("？") + text.count("?") >= 2 or bool(re.search(
                r"分别|各自|哪些.{0,20}(?:不同|区别|差异)|逐项|逐一", text))),
            toolbar=bool(re.search(r"工具栏|功能区|选项卡|菜单栏|点击菜单|菜单上|ribbon|toolbar", text, re.IGNORECASE))
                    and not re.search(r"右键|上下文菜单|整[个张]屏幕|所有文字|单元格|数据范围|数据源范围|表/区域", text),
            table=bool(re.search(r"用表格|整理成表格|以表格|表格形式", text)),
        )

    def instruction(self):
        rules = []
        if self.chars:
            rules.append(f"仅给结论，含标点最多{self.chars}个字符，不加标题、解释或 Markdown 标记")
        if self.single:
            rules.append("只写一个完整句子，不要标题、项目符号或附言")
        if self.items:
            rules.append(f"恰好列出{self.items}项，每项独占一行，不加标题。视频回答每项单独一条 claim")
        if self.table:
            rules.append("正文用带分隔行的 Markdown 表格")
        if self.toolbar:
            rules.append("只回答用户所问菜单、按钮或动作。不要抄写无关单元格、数据范围和其他控件。回看坐标由程序附加")
        if self.multiple:
            rules.append("逐项回答所有并列要求，每一项写清对应对象，无法核实的项明确标注")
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
        if self.table and not re.search(r"(?m)^\s*\|?\s*:?-{2,}:?\s*\|\s*:?-{2,}", text):
            return "需要 Markdown 表格"
        return ""
