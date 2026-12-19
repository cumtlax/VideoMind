"""字幕原文按 BM25 排序，语义分块命中后映射回原始字幕编号。"""
from collections import Counter, defaultdict
import math
import re
import sys

from embedding import Encoder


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


class Retriever:
    def __init__(self, cues, mode="auto", refresh=False, trace=False):
        self.cues = cues
        self.trace = trace
        self.encoder = None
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
                encoder = Encoder()
                texts, self.mapping = zip(*chunks(cues))
                self.matrix, status = encoder.index(texts, refresh)
                self.encoder = encoder
                if trace:
                    print(f"BGE · {len(texts)} 块 · {status}")
            except (ImportError, ValueError, OSError, RuntimeError) as exc:
                if mode == "hybrid":
                    raise ValueError(f"无法启用混合检索。{exc}") from exc
                print(f"使用 BM25 关键词检索。{exc}", file=sys.stderr)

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
        if self.encoder:
            vector = self.encoder.encode(["为这个句子生成表示以用于检索相关文章：" + query])[0]
            similarity = self.matrix @ vector
            single = {}
            paired = {}
            for score, ids in zip(similarity, self.mapping):
                table = single if len(ids) == 1 else paired
                for i in ids:
                    table[i] = max(table.get(i, -1), float(score))
            # 用原始相似度决定召回，再按单段得分区分同一窗口里的两条字幕。
            best = {}
            for i, score in single.items():
                window = paired.get(i, -1)
                if max(score, window) >= 0.5:
                    best[i] = max(score, 0.7 * window + 0.3 * score)
            semantic = sorted(best, key=best.get, reverse=True)
        ranked = fuse(lexical, semantic)[:5]
        if self.trace:
            for name, rows in [("BM25", lexical), ("BGE", semantic), ("RRF", ranked)]:
                print(name, [self.cues[i].id for i in rows[:5]])
        return [self.cues[i] for i in ranked]
