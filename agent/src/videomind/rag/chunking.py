import re

from videomind.rag.tokenization import normalize
from videomind.video.boundaries import TRANSITION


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
