"""字幕原文按 BM25 排序，语义分块命中后映射回原始字幕编号。"""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re
import sqlite3
import sys

import numpy as np

from videomind.embedding import Encoder, E5
from videomind.chapters import TRANSITION, divide
from videomind.review import simplified
from videomind.tokenization import HESITATION, keywords, normalize, terms, variants


def chunks(cues, boundaries=()):
    # 单段保持精确定位，邻接窗口补充被断句拆开的语义。
    for i, cue in enumerate(cues):
        start = 0
        while True:
            end = start + 240
            if end < len(cue.text):
                # 尽量在句末或单词边界切开，仍保留 32 字符重叠。
                tail = cue.text[start+160:end]
                breaks = list(re.finditer(r"[。！？；]|[.!?;](?=\s)", tail)) or list(re.finditer(r"\s", tail))
                if breaks:
                    end = start + 160 + breaks[-1].end()
            yield cue.text[start:end], (i,)
            if end >= len(cue.text):
                break
            start = end - 32
        if i and i not in boundaries and 0 <= cue.start - cues[i-1].end <= 3:
            yield cues[i-1].text[-120:] + " " + cue.text[:120], (i-1, i)


def passages(cues, boundaries):
    """将连续字幕组成短语段。话题转场、章节和明显停顿为硬边界。"""
    group, size = [], 0
    for i, cue in enumerate(cues):
        if group:
            previous = cues[i-1]
            hard = (i in boundaries or cue.start - previous.end > 3
                    or cue.end - cues[group[0]].start > 40 or len(group) >= 7
                    or size + len(cue.text) > 480 or TRANSITION.match(normalize(cue.text[:40])))
            sentence = re.search(r"[。！？.!?]$", previous.text.rstrip())
            if hard or (sentence and (size >= 150 or len(group) >= 4)):
                yield tuple(group)
                group, size = [], 0
        group.append(i)
        size += len(cue.text) + 1
    if group:
        yield tuple(group)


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
        return len(keys.intersection(terms(normalize(part))) | singles.intersection(simplified(part)))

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
    def __init__(self, cues, mode="auto", refresh=False, trace=False, *, incremental=False, previous=None):
        if not cues:
            raise ValueError("当前范围没有可检索的字幕")
        self.cues = cues
        self.positions = {cue.id: i for i, cue in enumerate(cues)}
        self.chapters = []
        start = 0
        for group in divide(cues):
            self.chapters.append(range(start, start + len(group)))
            start += len(group)
        self.boundaries = {chapter.start for chapter in self.chapters}
        self.groups = list(passages(cues, self.boundaries))
        self.parents = {i: group for group in self.groups for i in group}
        prefix = 0
        if previous is not None:
            for old, new in zip(previous.cues, cues):
                if old != new:
                    break
                prefix += 1
        self.normalized = (previous.normalized[:prefix] if prefix else [])
        self.normalized.extend(normalize(c.text) for c in cues[prefix:])
        self.noise = {i for i, text in enumerate(self.normalized) if HESITATION.fullmatch(text)}
        self.trace = trace
        self.encoder = None
        self.english = mostly_english(cues)
        self.multilingual = self.english and (E5 / "model_quantized.onnx").is_file()
        self.postings = defaultdict(list)
        self.joins = defaultdict(list)
        self.vocab = previous.vocab[:prefix] if prefix else []
        self.counts = previous.counts[:prefix] if prefix else []
        if prefix:
            # 复制倒排表，前一轮可能仍在读取旧快照。乱序补段时仅重排受影响的后缀。
            for term, rows in previous.postings.items():
                retained = [(i, n) for i, n in rows if i < prefix]
                if retained:
                    self.postings[term] = retained
        for i, text in enumerate(self.normalized):
            if i and self.parents[i] == self.parents[i-1]:
                boundary = self.normalized[i-1][-1:] + text[:1]
                if re.fullmatch(r"[\u4e00-\u9fff]{2}", boundary):
                    self.joins[boundary].append(i)
            if i < prefix:
                continue
            tokens = Counter(terms(text))
            self.vocab.append(set(tokens))
            self.counts.append(sum(tokens.values()))
            for token, count in tokens.items():
                self.postings[token].append((i, count))
        avg = sum(self.counts) / len(cues) or 1
        self.norm = [1.2 * (0.25 + 0.75 * n / avg) for n in self.counts]
        self.new_vectors = 0
        if mode != "keyword":
            try:
                reuse = previous is not None and previous.encoder and previous.multilingual == self.multilingual
                encoder = previous.encoder if reuse else Encoder(self.multilingual)
                pieces = list(chunks(cues, self.boundaries))
                pieces.extend((" ".join(cues[i].text for i in group), group)
                              for group in self.groups if len(group) > 2)
                self.texts, self.mapping = zip(*pieces)
                if incremental:
                    old = dict(zip(previous.vector_texts, previous.matrix)) if reuse and hasattr(previous, "vector_texts") else {}
                    self.vector_texts = [simplified(t) for t in self.texts]
                    self.matrix, self.new_vectors = encoder.incremental(
                        self.vector_texts, old, refresh)
                    status = f"新增向量 {self.new_vectors} · 复用前缀 {prefix} 条字幕"
                else:
                    self.matrix, status = encoder.index([simplified(t) for t in self.texts], refresh)
                self.encoder = encoder
                if trace:
                    print(f"{self.backend} · {len(self.texts)} 块 · {len(self.groups)} 个语段 · {status}")
            except (ImportError, ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                if mode == "hybrid":
                    raise ValueError(f"无法启用混合检索。{exc}") from exc
                print(f"使用 BM25 关键词检索。{exc}", file=sys.stderr)

    @property
    def backend(self):
        if self.encoder is None:
            return "BM25"
        return "E5" if self.multilingual else "BGE"

    def lexical(self, query, keys, scope):
        scores = Counter()
        for key in sorted(keys):
            # 只有中文双字词横跨同一语段内的断句时才补召回，引用仍指向两条原字幕。
            for i in self.joins.get(key, ()):
                if i in scope:
                    scores[i-1] += 0.5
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

    def semantic(self, vector, lexical, scope, cross_language):
        # 单条、相邻两条和完整语段分别计分，避免长段向量淹没精确的字幕位置。
        similarity = self.matrix @ vector
        single, paired, parent, focus, edges = {}, {}, {}, {}, {}
        for raw, ids, text in zip(similarity, self.mapping, self.texts):
            if ids[0] not in scope:
                continue
            score = float(raw)
            if len(ids) == 1:
                i = ids[0]
                if score > single.get(i, -math.inf):
                    single[i], focus[i] = score, text
            elif len(ids) == 2:
                for i in ids:
                    if score > paired.get(i, -math.inf):
                        paired[i] = score
                        if len(self.cues[i].text) > 1000:
                            raw_text = self.cues[i].text
                            edges[i] = raw_text[-120:] if i == ids[0] else raw_text[:120]
            else:
                for i in ids:
                    parent[i] = score
        threshold = (0.80 if lexical else 0.84) if self.multilingual else 0.5
        if cross_language and not lexical and len(single) >= 30:
            # 跨语言时看整条查询相对本视频背景的区分度，限制低分候选数量。
            background = np.fromiter(single.values(), dtype=float)
            peak = max(max(single.values()), max(paired.values(), default=-1))
            if peak >= 0.85 or peak >= background.mean() + 3.5 * background.std():
                threshold = min(threshold, max(0.82, peak - 0.02))
        best = {}
        for i, score in single.items():
            window = paired.get(i, -1)
            block = parent.get(i, -1)
            if i in self.noise or max(score, window, 0.5 * (block + score)) < threshold:
                continue
            best[i] = max(score, 0.7 * window + 0.3 * score, 0.4 * block + 0.6 * score)
            if window > score and i in edges:
                focus[i] = edges[i]
        return best, focus

    def rerank(self, candidates, lexical, dense, keys, query):
        """在有限候选上结合召回排名、罕见词覆盖、短语命中及语段支持。"""
        weights = {k: math.log((len(self.cues)+1)/(len(self.postings[k])+0.5))
                   for k in sorted(keys) if k in self.postings}
        total = sum(weights.values()) or 1
        bm_max = max(lexical.values(), default=1)
        positions = {i: rank for rank, i in enumerate(candidates)}
        peak = max(dense.values(), default=0)

        def score(i):
            text = self.normalized[i]
            direct = self.vocab[i]
            nearby = set().union(*(self.vocab[j] for j in self.parents[i]))
            coverage = sum(w for k, w in weights.items() if k in direct) / total
            support = sum(w for k, w in weights.items() if k in nearby) / total
            semantic = max(0, 1 - (peak - dense[i]) / 0.06) if i in dense else 0
            return (0.32 / (1 + positions[i] / 5) + 0.26 * semantic
                    + 0.20 * lexical.get(i, 0) / bm_max + 0.16 * coverage
                    + 0.06 * support + 0.15 * (query in text))
        ranked = sorted(candidates, key=score, reverse=True)
        # 完全相同的字幕优先只留一处，但不丢失只剩重复行的结果。
        selected, duplicates, texts = [], [], set()
        for i in ranked:
            text = self.normalized[i]
            (duplicates if text in texts else selected).append(i)
            texts.add(text)
        return (selected + duplicates)[:5]

    def scope(self, chapter):
        if chapter and not 1 <= chapter <= len(self.chapters):
            raise ValueError(f"章节编号应为 1 到 {len(self.chapters)}。")
        return self.chapters[chapter-1] if chapter else range(len(self.cues))

    def search(self, query, *, original=None, chapter=0):
        scope = self.scope(chapter)
        original_case = simplified(query.strip())
        query = normalize(query)
        keys = keywords(query)
        other = normalize(original) if original else ""
        if not keys:
            return self.search(other, chapter=chapter) if other and other != query else []
        lexical = self.lexical(query, keys, scope)
        if other and other != query:
            extra = keywords(other)
            for i, score in self.lexical(other, extra, scope).items():
                lexical[i] = max(lexical[i], score * 0.8)
            keys |= extra
        dense, focus = {}, {}
        if self.encoder and (not self.english or self.multilingual or lexical):
            prefix = "query: " if self.multilingual else "为这个句子生成表示以用于检索相关文章："
            phrases = [original_case]
            if other and other != query and (self.multilingual or not self.english):
                phrases.append(other)
            vectors = self.encoder.encode([prefix + text for text in phrases])
            for n, (text, vector) in enumerate(zip(phrases, vectors)):
                cross = self.multilingual and bool(re.search(r"[\u4e00-\u9fff]", text))
                hits, fragments = self.semantic(vector, lexical if not n else {}, scope, cross)
                for i, score in hits.items():
                    adjusted = score - 0.01 * n
                    if adjusted > dense.get(i, -math.inf):
                        dense[i], focus[i] = adjusted, fragments[i]
        # 译文只命中一个泛词时，不能用它放宽整个查询的语义阈值。
        if self.encoder and self.multilingual and other and other != query:
            # 词项散落在相距很远的语段时，不视为共同支持。优先保护原问题中出现的术语。
            translated = [variants(k) for k in keywords(query)]
            original_keys = keywords(other)
            protected = any(self.vocab[i] & original_keys for i in lexical)
            if len(translated) >= 3 and not protected:
                groups = {self.parents[i] for i in lexical}
                matched = False
                for group in groups:
                    vocab = set().union(*(self.vocab[j] for j in group))
                    if sum(bool(forms & vocab) for forms in translated) >= 2:
                        matched = True
                        break
                if not matched:
                    if len(translated) >= 4 and max(dense.values(), default=0) < 0.84:
                        if self.trace:
                            print("改写词覆盖不足，未找到可信候选")
                        return []
                    if dense:
                        lexical = Counter({i: s for i, s in lexical.items() if i in dense})
        sparse_order = sorted(lexical, key=lambda i: (-lexical[i], i))
        dense_order = sorted(dense, key=dense.get, reverse=True)
        candidates = fuse(sparse_order, dense_order)
        ranked = self.rerank(candidates, lexical, dense, keys, query)
        if self.trace:
            stages = [("BM25", sparse_order)]
            if self.encoder:
                stages.append((self.backend, dense_order))
            for name, rows in stages + [("RRF", candidates), ("重排序", ranked)]:
                print(name, [self.cues[i].id for i in rows[:5]])
        return [excerpt(self.cues[i], keys, focus.get(i, "")) for i in ranked]

    def expand(self, hits, limit=12):
        """先保留直接命中，再按距离补充父语段中的原始字幕。"""
        rows = list(hits)
        included = {c.id for c in rows}
        neighbors = []
        for rank, hit in enumerate(hits):
            i = self.positions[hit.id]
            neighbors.extend((abs(j-i), rank, j) for j in self.parents[i] if j != i)
        for _, _, j in sorted(neighbors):
            if len(rows) >= limit:
                break
            cue = self.cues[j]
            if cue.id not in included and j not in self.noise:
                included.add(cue.id)
                rows.append(cue)
        if self.trace:
            print("语段补充", [c.id for c in rows[len(hits):]])
        return rows
