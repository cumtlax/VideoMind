"""识别 OCR 中的规则表格。保留单元格和原行，不推断缺列或合并单元格。"""

import re
from html.parser import HTMLParser

from videomind.rag.tokenization import keywords

_HTML = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL)
_RULE = re.compile(r":?-{2,}:?")


class _Rows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cell = None
        self.valid = True

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in {"td", "th"}:
            if any(k in {"rowspan", "colspan"} and v != "1" for k, v in attrs):
                self.valid = False
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif data.strip():
            self.valid = False

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.cell is not None and self.rows:
            self.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None


def _convert(match):
    parser = _Rows()
    parser.feed(match[0])
    rows = parser.rows
    if (not parser.valid or len(rows) < 2 or len(rows[0]) < 2
            or any(not row or any("|" in c for c in row) for row in rows)):
        return match[0]
    if any(len(row) != len(rows[0]) for row in rows):
        # 缺列的位置未知，只保留行内相邻文字，不将字段错误绑定到表头。
        return "\n【不规则表格，列对应关系未确认】\n" + "\n".join("；".join(row) for row in rows) + "\n"
    rows.insert(1, ["---"] * len(rows[0]))
    return "\n" + "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"


def normalize_ocr(text):
    return _HTML.sub(_convert, text).strip() if "<table" in text.lower() else text


def tables(text):
    """返回表头、数据行和行号。没有列分隔依据的纯文本留给语义核验。"""
    header = None
    for i, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line or not ("|" in line or "\t" in line):
            header = None
            continue
        cells = [c.strip() for c in line.removeprefix("|").removesuffix("|").split("|" if "|" in line else "\t")]
        if len(cells) < 2:
            header = None
        elif header is None:
            header, start = cells, i
        elif len(cells) != len(header):
            header = None
        elif not all(_RULE.fullmatch(c) for c in cells):
            yield header, cells, start, i


def table_excerpt(text, keys, limit):
    """优先保留命中行，按原顺序携带表头。不同表之间保留分隔。"""
    lines = text.splitlines()
    rows = list(tables(text))
    if not rows:
        return None
    scored = sorted(rows, key=lambda r: (-len(keys & keywords(lines[r[3]])),
                                         -len(keys & keywords(lines[r[2]])), r[3]))
    chosen = set()
    blocks = set()
    budget = limit - len("【表格节选】\n")
    for _, _, head, pos in scored:
        need = {head, pos}
        if head + 1 < pos and re.fullmatch(r"[\s|:-]+", lines[head + 1]):
            need.add(head + 1)
        if head and 0 < len(lines[head-1]) <= 80 and "|" not in lines[head-1] and "\t" not in lines[head-1]:
            need.add(head-1)
        start = min(need)
        cost = sum(len(lines[i]) + 1 for i in need - chosen) + (start not in blocks)
        if cost <= budget:
            budget -= cost
            chosen.update(need)
            blocks.add(start)
    if chosen:
        return "【表格节选】\n" + "\n".join(("\n" if i in blocks else "") + lines[i] for i in sorted(chosen))
    return "表格单行过长，请按原片时刻核对画面。"
