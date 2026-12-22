"""根据话题、停顿和时长分章。每章独立校验和落盘，重启后只补缺失的章节。"""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from videomind.evidence import validate
from videomind.media import stamp
from videomind.overview import Overview, RULES, combine, compact, present, summarize
from videomind.tokenization import terms
from videomind.review import simplified


PROMPT = "请用简体中文提炼本章标题、核心知识点和结论，保留技术术语，逐条标出依据。"
TRANSITION = re.compile(
    r"^(?:好[，,。 ]*)?(?:我们)?(?:接下来|下面我们|再来?看|再回顾|最后我们|第.{1,4}(?:章|节|部分)|"
    r"(?:so[, ]+)?(?:the other thing|next|finally|moving on|let['’]s move|now let['’]s)\b)", re.I)
STOP = set("the and that this for you are have with from what can there here about like just into".split())


def divide(cues):
    """只在字幕之间切分，边界与模型、提问和 token 预算无关。"""
    if not cues:
        return []
    words = [Counter(t for t in terms(simplified(c.text[:400]))
                     if len(t) >= 2 and t not in STOP and not (t.isascii() and len(t) < 3))
             for c in cues]

    def window(start, end):
        counts = Counter()
        for row in words[start:end]:
            counts.update(row)
        return counts

    def score(i, first):
        left = window(max(first, i - 8), i)
        right = window(i, i + 8)
        norm = math.sqrt(sum(x*x for x in left.values()) * sum(x*x for x in right.values()))
        similarity = sum(n * right[t] for t, n in left.items()) / norm if norm else 0
        pause = min(1, max(0, cues[i].start - cues[i-1].end) / 4)
        transition = bool(TRANSITION.match(simplified(cues[i].text[:40]).strip()))
        distance = abs(cues[i].start - cues[first].start - 390) / 180
        sentence = bool(re.search(r"[。！？.!?]$", cues[i-1].text.rstrip()))
        return 1 - similarity + 0.35 * pause + 0.65 * transition + 0.2 * sentence - 0.35 * distance

    groups = []
    first = 0
    last = max(c.end for c in cues)
    while last - cues[first].start > 540:
        candidates = []
        for i in range(first + 1, len(cues)):
            elapsed = cues[i].start - cues[first].start
            if elapsed > 540:
                if not candidates:
                    candidates.append(i)
                break
            if elapsed >= 180 and last - cues[i].start >= 150:
                candidates.append(i)
        if not candidates:
            break
        cut = max(candidates, key=lambda i: score(i, first))
        groups.append(cues[first:cut])
        first = cut
    groups.append(cues[first:])
    return groups


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass
class Chapter:
    number: int
    cues: list
    path: Path

    @property
    def label(self):
        start = stamp(self.cues[0].start).split(".")[0]
        end = stamp(max(c.end for c in self.cues)).split(".")[0]
        return f"第 {self.number} 章  {start}–{end}"

    def restore(self, data, link):
        # 长字幕在生成摘要时可能拆为 S0001-1 等片段。逐一核对当前章节和原文。
        originals = {c.id: c for c in self.cues}
        seen = {}
        for claim in data["claims"]:
            for ref in claim["sources"]:
                key, quote = ref["id"], ref["quote"]
                if not isinstance(key, str) or not re.fullmatch(r"S\d+(?:-\d+)*", key):
                    raise ValueError("无效字幕编号")
                base = originals[key.split("-")[0]]
                if (not isinstance(quote, str) or not quote.strip() or quote not in base.text
                        or (base.id == key and quote != base.text)):
                    raise ValueError("缓存引用与当前字幕不一致")
                seen[key] = replace(base, id=key, text=quote)
        detailed, parsed = validate({"claims": data["claims"]}, seen, link)
        title = data["title"]
        if not isinstance(title, str) or not title.strip() or len(title) > 48:
            raise ValueError("无效的章节标题")
        parsed["title"] = title
        return present(parsed, seen, detailed), seen

    def load(self, link):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["key"] != self.path.stem:
                return None
            return self.restore(data, link)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
            return None

    def build(self, model, link, trace):
        overview = summarize(model, self.cues, PROMPT, trace=trace, chapter=True)
        if not overview.complete or not overview.claims:
            raise ValueError(overview.brief)
        # 只保留经过校验的字段，不缓存聊天历史、模型原始响应或带来源参数的链接。
        claims = []
        for item in overview.claims:
            claim = {"answer": item["answer"], "sources": [
                {"id": ref["id"], "quote": ref["quote"]} for ref in item["sources"]]}
            if isinstance(item.get("subject"), str):
                claim["subject"] = item["subject"]
            claims.append(claim)
        data = {"key": self.path.stem, "title": overview.title or overview.brief.splitlines()[0][:24],
                "claims": claims}
        result = self.restore(data, link)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.path.parent) as folder:
            staged = Path(folder) / "chapter.json"
            staged.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            staged.replace(self.path)
        return result


class ChapterBook:
    def __init__(self, cues, *, link=None, trace=False, refresh=False):
        self.link, self.trace = link, trace
        self.refresh = refresh
        self.built = set()
        self.cues = cues
        self._chapters = None

    @property
    def chapters(self):
        if self._chapters is None:
            config = ["chapter-v1", RULES, PROMPT, os.getenv("BASE_URL"), os.getenv("MODEL")]
            root = Path(".videomind/chapters")
            self._chapters = []
            for n, group in enumerate(divide(self.cues), 1):
                key = digest([config, [(c.id, c.start, c.end, c.text) for c in group]])
                self._chapters.append(Chapter(n, group, root / f"{key}.json"))
        return self._chapters

    def select(self, number):
        if number is None:
            return self.chapters
        if not 1 <= number <= len(self.chapters):
            raise ValueError(f"章节编号应为 1 到 {len(self.chapters)}。")
        return [self.chapters[number - 1]]

    def prepare(self, model, number=None):
        selected = self.select(number)
        rows = []
        for chapter in selected:
            result = None if self.refresh and chapter.number not in self.built else chapter.load(self.link)
            if self.trace:
                print(chapter.label, "命中章节缓存" if result else "正在生成章节摘要")
            if result is None:
                try:
                    result = chapter.build(model, self.link, self.trace)
                    self.built.add(chapter.number)
                except ValueError as exc:
                    raise ValueError(f"{chapter.label} 未完成。{exc} 已完成章节可以复用，重新执行时去掉 --refresh。") from exc
            rows.append((chapter, *result))
        return rows

    def outline(self, model, number=None):
        rows = self.prepare(model, number)
        sections = []
        for chapter, overview, _ in rows:
            url = self.link(chapter.cues[0].start) if self.link else ""
            heading = f"{chapter.label}  {overview.title}"
            body = overview.brief if number else overview.brief.splitlines()[0]
            sections.append("\n".join(filter(None, (heading, body, url))))
        title = rows[0][1].title if number else ""
        return Overview("\n\n".join(sections), "\n\n".join(row.evidence for _, row, _ in rows), title=title)

    def focus(self, number, title):
        chapter = self.select(number)[0]
        return {"number": number, "title": title, "start": chapter.cues[0].start,
                "end": max(c.end for c in chapter.cues)}

    def overview(self, model, question, history=()):
        if len(self.chapters) == 1:
            return summarize(model, self.cues, question, history, self.link, self.trace)
        rows = self.prepare(model)
        groups = [compact({"claims": row.claims}) for _, row, _ in rows]
        evidence = {k: cue for _, _, seen in rows for k, cue in seen.items()}
        return combine(model, groups, evidence, question, self.link, self.trace, history=history)
