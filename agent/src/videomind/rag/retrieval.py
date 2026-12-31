"""视频检索和历史召回共用的 BM25 倒排索引。向量召回由 hybrid 调用 pgvector。"""

import math
import re
from collections import Counter, defaultdict
from dataclasses import replace

from videomind.rag.chunking import SPEECH, passages
from videomind.rag.tokenization import HESITATION, normalize, terms, variants
from videomind.video.boundaries import divide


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


def mostly_english(cues):
    sample = " ".join(c.text[:200] for c in cues[:: max(1, len(cues) // 100)])
    return len(re.findall("[A-Za-z]", sample)) > 0.65 * max(1, sum(c.isalpha() for c in sample))


class Retriever:
    def __init__(self, cues, kinds=()):
        if not cues:
            raise ValueError("当前范围没有可检索的字幕")
        self.cues = cues
        self.positions = {cue.id: i for i, cue in enumerate(cues)}
        self.boundaries = set()
        start = 0
        for group in divide(cues):
            self.boundaries.add(start)
            start += len(group)
        self.groups = list(passages(cues, self.boundaries))
        self.parents = {i: group for group in self.groups for i in group}
        self.normalized = [normalize(c.text) for c in cues]
        self.noise = {i for i, text in enumerate(self.normalized) if HESITATION.fullmatch(text)}
        self.english = mostly_english(cues)
        self.postings = defaultdict(list)
        self.han_df = Counter()
        self.joins = defaultdict(list)
        self.vocab = []
        previous = None
        self.counts = []
        for i, text in enumerate(self.normalized):
            self.han_df.update(set(re.findall("[一-鿿]", text)))
            if not kinds or kinds[i] in SPEECH:
                if (previous is not None and self.parents[i] == self.parents[previous]
                        and cues[i].start - cues[previous].end <= 3):
                    boundary = self.normalized[previous][-1:] + text[:1]
                    if re.fullmatch(r"[\u4e00-\u9fff]{2}", boundary):
                        self.joins[boundary].append((previous, i))
                previous = i
            tokens = Counter(terms(text))
            self.vocab.append(set(tokens))
            self.counts.append(sum(tokens.values()))
            for token, count in tokens.items():
                self.postings[token].append((i, count))
        avg = sum(self.counts) / len(cues) or 1
        self.norm = [1.2 * (0.25 + 0.75 * n / avg) for n in self.counts]

    def lexical(self, query, keys, scope):
        scores = Counter()
        for key in sorted(keys):
            # 只有中文双字词横跨同一语段内的断句时才补召回，引用仍指向两条原字幕。
            for left, i in self.joins.get(key, ()):
                if i in scope and left in scope:
                    scores[left] += 0.5
                    scores[i] += 0.5
            for form in sorted(variants(key)):
                rows = self.postings.get(form, ())
                idf = math.log((len(self.cues) + 1) / (len(rows) + 0.5))
                weight = 1 if form == key else 0.6
                for i, tf in rows:
                    if i in scope:
                        scores[i] += weight * idf * tf * 2.2 / (tf + self.norm[i])
        if re.fullmatch(r"[\u4e00-\u9fff]", query):
            for i in scope:
                if query in self.normalized[i]:
                    scores[i] += 1
        return scores
