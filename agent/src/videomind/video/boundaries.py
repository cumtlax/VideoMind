import math
import re
from collections import Counter

from videomind.rag.tokenization import terms
from videomind.utils import simplified

TRANSITION = re.compile(
    r"^(?:好[，,。 ]*)?(?:我们)?(?:接下来|下面我们|再来?看|再回顾|最后我们|第.{1,4}(?:章|节|部分)|"
    r"(?:so[, ]+)?(?:the other thing|next|finally|moving on|let['’]s move|now let['’]s)\b)", re.IGNORECASE)
STOP = {"the", "and", "that", "this", "for", "you", "are", "have", "with", "from", "what", "can", "there", "here", "about", "like", "just", "into"}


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
