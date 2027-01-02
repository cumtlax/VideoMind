"""视频检索和历史召回共用的 BM25 倒排索引。向量召回由 hybrid 调用 pgvector。"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from videomind.rag.tokenization import keywords, normalize, terms, variants


def passages(cues):
    """按时间间隔与片段大小组合连续字幕。"""
    group, size = [], 0
    for i, cue in enumerate(cues):
        if group:
            previous = cues[i-1]
            hard = (cue.start - previous.end > 3
                    or cue.end - cues[group[0]].start > 40 or len(group) >= 7
                    or size + len(cue.text) > 480)
            sentence = re.search(r"[。！？.!?]$", previous.text.rstrip())
            if hard or (sentence and (size >= 150 or len(group) >= 4)):
                yield tuple(group)
                group, size = [], 0
        group.append(i)
        size += len(cue.text) + 1
    if group:
        yield tuple(group)


SPEECH = {"ASR", "SUBTITLE"}
SCREENS = {"OCR", "FRAME_DESCRIPTION"}


def with_neighbors(ranked, candidates, *, limit=14, query=""):
    """以实际毫秒和同主题为界。保留原始命中，再补连续问答、同期口述和画面文字。"""
    if not ranked or len(ranked) >= limit:
        return list(ranked)
    known = {r[0] for r in ranked}
    speech = [r for r in candidates if r[1] in SPEECH]
    positions = {r[0]: i for i, r in enumerate(speech)}
    keys = keywords(query)
    screens = [r for r in candidates if r[1] in SCREENS]
    extra = {}

    def offer(row, score):
        if row[0] in known or row[1] == "VIDEO_METADATA":
            return
        if row[0] not in extra or score < extra[row[0]][0]:
            extra[row[0]] = (score, row)

    for rank, (sid, kind, start, end, text) in enumerate(ranked):
        if kind == "VIDEO_METADATA":
            continue
        if sid in positions:
            i = positions[sid]
            missing = keys - keywords(text)
            forward = text.rstrip().endswith(("？", "?", "，", ",", "：", ":"))
            for direction in (1, -1):
                prev = speech[i]
                for step in range(1, 7):
                    j = i + step * direction
                    if not 0 <= j < len(speech):
                        break
                    row = speech[j]
                    left, right = (prev, row) if direction == 1 else (row, prev)
                    if right[2] - left[3] > 3000 or max(start - row[3], row[2] - end) > 15000:
                        break
                    if step > 3 and (not forward or direction < 0 or prev[4].rstrip().endswith(("。", "！", "？", "!", "?"))):
                        break
                    overlap = missing & keywords(row[4])
                    score = rank + (step - 1) * (1 if forward and direction > 0 else 4)
                    offer(row, score - min(2, len(overlap)))
                    prev = row
        # 同帧 OCR 与描述分别保留，描述仍只能用来定位。不同模态之间不能拼接词语。
        for row in (screens if kind in SPEECH else candidates):
            other = row[1]
            if other == kind or (kind in SPEECH and other in SPEECH):
                continue
            gap = max(0, start - row[3], row[2] - end)
            if gap > 3000:
                continue
            if other in SCREENS and kind in SCREENS and row[2] != start:
                continue
            if other == "FRAME_DESCRIPTION" and kind in SPEECH:
                continue
            offer(row, rank + gap / 1000 - (other == "OCR"))
    extras = sorted(extra.values(), key=lambda pair: (pair[0], pair[1][2]))
    return [*ranked, *(row for _, row in extras[:limit - len(ranked)])]


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking[:20], 1):
            scores[i] += 1 / (10 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def excerpt(cue, keys, limit=1000):
    """保留连续原文，以命中词最密集的窗口为中心。"""
    if len(cue.text) <= limit:
        return cue
    offsets = range(0, len(cue.text), limit // 2)
    singles = {k for k in keys if len(k) == 1 and not k.isascii()}

    def overlap(pos):
        part = cue.text[pos : pos + limit]
        return len(keys.intersection(terms(normalize(part))) | singles.intersection(part))

    offset = max(offsets, key=overlap)
    offset = min(offset, len(cue.text) - limit)
    end = offset + limit
    # 不能把窗口边缘截断的数字提供给模型。
    while offset < end and offset and cue.text[offset - 1].isdigit() and cue.text[offset].isdigit():
        offset += 1
    while end > offset and end < len(cue.text) and cue.text[end].isdigit() and cue.text[end - 1].isdigit():
        end -= 1
    return replace(cue, text=cue.text[offset:end])


class Retriever:
    def __init__(self, cues, kinds=()):
        if not cues:
            raise ValueError("当前范围没有可检索的字幕")
        self.cues = cues
        self.positions = {cue.id: i for i, cue in enumerate(cues)}
        parents = {i: group for group in passages(cues) for i in group}
        self.normalized = [normalize(c.text) for c in cues]
        self.postings = defaultdict(list)
        self.joins = defaultdict(list)
        self.vocab = []
        previous = None
        counts = []
        for i, text in enumerate(self.normalized):
            if not kinds or kinds[i] in SPEECH:
                if (previous is not None and parents[i] == parents[previous]
                        and cues[i].start - cues[previous].end <= 3):
                    boundary = self.normalized[previous][-1:] + text[:1]
                    if re.fullmatch(r"[\u4e00-\u9fff]{2}", boundary):
                        self.joins[boundary].append((previous, i))
                previous = i
            tokens = Counter(terms(text))
            self.vocab.append(set(tokens))
            counts.append(sum(tokens.values()))
            for token, count in tokens.items():
                self.postings[token].append((i, count))
        avg = sum(counts) / len(cues) or 1
        self.norm = [1.2 * (0.25 + 0.75 * n / avg) for n in counts]

    def lexical(self, query, keys):
        scores = Counter()
        for key in sorted(keys):
            # 只有中文双字词横跨同一语段内的断句时才补召回，引用仍指向两条原字幕。
            for left, i in self.joins.get(key, ()):
                scores[left] += 0.5
                scores[i] += 0.5
            for form in sorted(variants(key)):
                rows = self.postings.get(form, ())
                idf = math.log((len(self.cues) + 1) / (len(rows) + 0.5))
                weight = 1 if form == key else 0.6
                for i, tf in rows:
                    scores[i] += weight * idf * tf * 2.2 / (tf + self.norm[i])
        if re.fullmatch(r"[\u4e00-\u9fff]", query):
            for i, text in enumerate(self.normalized):
                if query in text:
                    scores[i] += 1
        return scores
