import math
import re
from collections import Counter

from videomind.rag.tokenization import terms

TRANSITION = re.compile(
    r"^(?:好[，,。 ]*)?(?:我们)?(?:接下来|下面我们|再来?看|再回顾|最后我们|第.{1,4}(?:章|节|部分)|"
    r"(?:so[, ]+)?(?:the other thing|next|finally|moving on|let['’]s move|now let['’]s)\b)", re.IGNORECASE)
STOP = {"the", "and", "that", "this", "for", "you", "are", "have", "with", "from", "what", "can", "there", "here", "about", "like", "just", "into"}


def divide(cues):
    """只在字幕之间切分，边界与模型、提问和 token 预算无关。"""
    if not cues:
        return []
    words = [Counter(t for t in terms(c.text[:400])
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
        transition = bool(TRANSITION.match(cues[i].text[:40].strip()))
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


# 与长视频摘要的批次边界分开，仅使用明确的换题信号。
TOPIC_CHANGE = re.compile(
    r"(?:下一(?:道?题|个(?:例子|案例|问题|主题|话题|变体))|换一个(?:例子|问题|话题)|"
    r"下面(?:我们)?(?:来)?(?:看|讲)另一个|第[一二三四五六七八九十\d]+(?:道题|个案例|个例子|章)|"
    r"\b(?:next (?:problem|example|topic|case|chapter)|moving on to|another example)\b)", re.IGNORECASE
)


def topic_window(rows, topic, *, inferred=False):
    """按语篇切换点分组。限定语在正文有显著优势时才收窄，平局或信号不足保留全部。"""
    speech = [r for r in rows if r[1] in ("ASR", "SUBTITLE")]
    if len(speech) < 4:
        return None
    blocks = [[]]
    for row in speech:
        if blocks[-1] and TOPIC_CHANGE.search(row[4][:48]):
            blocks.append([])
        blocks[-1].append(row)
    if len(blocks) == 1:
        return None
    keys = {t for t in terms(topic) if len(t) >= 2 and t not in STOP}
    if not keys:
        return None
    scores = []
    for i, block in enumerate(blocks):
        freq = Counter(t for row in block for t in terms(row[4]) if t in keys)
        # 换题时常回顾前一题。优先多次出现的限定词，单次提及只给予部分权重。
        score = sum(min(7, freq[k]) for k in keys)
        scores.append((score, i, len(freq)))
    (best, i, covered), (second, _, _) = sorted(scores, reverse=True)[:2]
    if inferred:
        if covered < 4 or best < 9 or best < 1.9 * second:
            return None
    elif covered < len(keys) * 0.6 or best < 2 or best < 1.4 * second:
        return None
    begin = blocks[i][0][2] if i else rows[0][2]
    end = blocks[i+1][0][2] if i+1 < len(blocks) else float("inf")
    return [r for r in rows if begin <= r[2] < end and r[1] != "VIDEO_METADATA"]


def topic_span(question, speech):
    """只有用户点名一个主题且原文出现明确转场才划界，不按时长截断。"""
    match = re.search(r"《([^》]+)》|([\w+·]{2,24})\s*(?:测试|实测|实验|阶段|环节|场景)",question)
    if not match:
        return None
    name=match[1] or re.split(r"里|中的|中|的|在|下|看",match[2])[-1]
    if len(name)<2 or re.search("和|以及|与",name):
        return None
    anchors=[t for t,text in speech if name.casefold() in text.casefold()]
    if len(anchors)!=1:
        return None
    start=anchors[0]
    for t,text in speech:
        if t>start and (TOPIC_CHANGE.search(text) or re.search(r"换到|切换到|转到另|接下来换|下一(?:款|组|场|项)",text)):
            return start,t
    return None
