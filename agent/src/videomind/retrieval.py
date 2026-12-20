"""字幕原文按 BM25 排序，语义分块命中后映射回原始字幕编号。"""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re
import sys

from videomind.embedding import Encoder, E5


def terms(text):
    for word in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for i in range(len(word)-1):
                yield word[i:i+2]


def chunks(cues):
    # 单段保持精确定位，邻接窗口补充被断句拆开的语义。
    for i, cue in enumerate(cues):
        start = 0
        while True:
            yield cue.text[start:start+240], (i,)
            if start + 240 >= len(cue.text):
                break
            start += 208
        if i and 0 <= cue.start - cues[i-1].end <= 3:
            yield cues[i-1].text[-120:] + " " + cue.text[:120], (i-1, i)


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking[:20], 1):
            scores[i] += 1 / (10 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def excerpt(cue, keys, semantic_text="", limit=1000):
    """保留连续原文，以命中词最密集的窗口或最佳向量块为中心。"""
    if len(cue.text) <= limit:
        return cue
    offsets = range(0, len(cue.text), limit // 2)
    singles = {k for k in keys if len(k) == 1 and not k.isascii()}

    def overlap(pos):
        part = cue.text[pos:pos+limit]
        return len(keys.intersection(terms(part)) | singles.intersection(part))

    offset = max(offsets, key=overlap)
    if semantic_text and not overlap(offset):
        offset = max(0, cue.text.find(semantic_text) - (limit-len(semantic_text)) // 2)
    offset = min(offset, len(cue.text)-limit)
    end = offset + limit
    # 不能把窗口边缘截断的数字提供给模型。
    while offset < end and offset and cue.text[offset-1].isdigit() and cue.text[offset].isdigit():
        offset += 1
    while end > offset and end < len(cue.text) and cue.text[end].isdigit() and cue.text[end-1].isdigit():
        end -= 1
    return replace(cue, text=cue.text[offset:end])


def mostly_english(cues):
    sample = " ".join(c.text[:200] for c in cues[::max(1, len(cues)//100)])
    return len(re.findall("[A-Za-z]", sample)) > 0.65 * max(1, sum(c.isalpha() for c in sample))


class Retriever:
    def __init__(self, cues, mode="auto", refresh=False, trace=False):
        self.cues = cues
        self.trace = trace
        self.encoder = None
        self.english = mostly_english(cues)
        self.multilingual = self.english and (E5 / "model_quantized.onnx").is_file()
        self.postings = defaultdict(list)
        counts = []
        for i, cue in enumerate(cues):
            tokens = Counter(terms(cue.text))
            counts.append(sum(tokens.values()))
            for token, count in tokens.items():
                self.postings[token].append((i, count))
        avg = sum(counts) / len(cues) or 1
        self.norm = [1.2 * (0.25 + 0.75 * n / avg) for n in counts]
        if mode != "keyword":
            try:
                encoder = Encoder(self.multilingual)
                self.texts, self.mapping = zip(*chunks(cues))
                self.matrix, status = encoder.index(self.texts, refresh)
                self.encoder = encoder
                if trace:
                    print(f"{'E5' if self.multilingual else 'BGE'} · {len(self.texts)} 块 · {status}")
            except (ImportError, ValueError, OSError, RuntimeError) as exc:
                if mode == "hybrid":
                    raise ValueError(f"无法启用混合检索。{exc}") from exc
                print(f"使用 BM25 关键词检索。{exc}", file=sys.stderr)

    @property
    def backend(self):
        if self.encoder is None:
            return "BM25"
        return "E5" if self.multilingual else "BGE"

    def search(self, query):
        keys = set(terms(query))
        if not keys:
            return []
        scores = Counter()
        for key in sorted(keys):
            rows = self.postings.get(key, [])
            idf = math.log((len(self.cues) + 1) / (len(rows) + 0.5))
            for i, tf in rows:
                scores[i] += idf * tf * 2.2 / (tf + self.norm[i])
        if re.fullmatch(r"[\u4e00-\u9fff]", query.strip()):
            for i, cue in enumerate(self.cues):
                if query.strip() in cue.text:
                    scores[i] += 1
        lexical = sorted(scores, key=lambda i: (-scores[i], i))
        semantic = []
        focus = {}
        if self.encoder and (not self.english or self.multilingual or lexical):
            prefix = "query: " if self.multilingual else "为这个句子生成表示以用于检索相关文章："
            vector = self.encoder.encode([prefix + query])[0]
            similarity = self.matrix @ vector
            single = {}
            paired = {}
            edges = {}
            for score, ids, text in zip(similarity, self.mapping, self.texts):
                table = single if len(ids) == 1 else paired
                for i in ids:
                    if float(score) > table.get(i, -math.inf):
                        table[i] = float(score)
                        if len(ids) == 1:
                            focus[i] = text
                        else:
                            raw = self.cues[i].text
                            edges[i] = raw[-120:] if i == ids[0] else raw[:120]
            # 用原始相似度决定召回，再按单段得分区分同一窗口里的两条字幕。
            best = {}
            # E5 的余弦分数集中在较高区间。没有词项支持时提高准入门槛。
            threshold = (0.80 if lexical else 0.84) if self.multilingual else 0.5
            for i, score in single.items():
                window = paired.get(i, -1)
                if max(score, window) >= threshold:
                    best[i] = max(score, 0.7 * window + 0.3 * score)
                    if window > score:
                        focus[i] = edges[i]
            semantic = sorted(best, key=best.get, reverse=True)
        ranked = fuse(lexical, semantic)[:5]
        if self.trace:
            for name, rows in [("BM25", lexical), ("E5" if self.multilingual else "BGE", semantic), ("RRF", ranked)]:
                print(name, [self.cues[i].id for i in rows[:5]])
        return [excerpt(self.cues[i], keys, focus.get(i, "")) for i in ranked]
