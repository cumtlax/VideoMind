import re
from bisect import bisect_right

from videomind.rag.tokenization import keywords, normalize
from videomind.video.boundaries import TOPIC_CHANGE, TRANSITION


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


SPEECH = {"ASR", "SUBTITLE"}
SCREENS = {"OCR", "FRAME_DESCRIPTION"}


def with_neighbors(ranked, candidates, *, limit=14, query=""):
    """以实际毫秒和同主题为界。保留原始命中，再补连续问答、同期口述和画面文字。"""
    if not ranked or len(ranked) >= limit:
        return list(ranked)
    known = {r[0] for r in ranked}
    speech = [r for r in candidates if r[1] in SPEECH]
    positions = {r[0]: i for i, r in enumerate(speech)}
    cuts = [r[2] for r in speech if TOPIC_CHANGE.search(r[4][:48])]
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
        topic = bisect_right(cuts, start)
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
                    if (right[2] - left[3] > 3000 or max(start - row[3], row[2] - end) > 15000
                            or bisect_right(cuts, row[2]) != topic):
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
            if gap > 3000 or bisect_right(cuts, row[2]) != topic:
                continue
            if other in SCREENS and kind in SCREENS and row[2] != start:
                continue
            if other == "FRAME_DESCRIPTION" and kind in SPEECH:
                continue
            offer(row, rank + gap / 1000 - (other == "OCR"))
    extras = sorted(extra.values(), key=lambda pair: (pair[0], pair[1][2]))
    return [*ranked, *(row for _, row in extras[:limit - len(ranked)])]
