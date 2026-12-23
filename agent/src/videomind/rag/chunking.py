import re

from videomind.rag.tokenization import normalize
from videomind.video.boundaries import TRANSITION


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
