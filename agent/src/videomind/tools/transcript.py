from dataclasses import replace

from langchain_core.tools import tool

from videomind.rag.retrieval import excerpt
from videomind.rag.tokenization import normalize, terms
from videomind.tools.state import ToolContext
from videomind.video.media import interval


def show(ctx: ToolContext, rows):
    lines = []
    remaining = 6000
    keys = set(terms(normalize(ctx.question)))
    for c in rows:
        if remaining < 150:
            lines.append("已截断，请缩小时间范围。")
            break
        c = excerpt(c, keys, limit=min(1000, remaining - 80))
        if not c.text.strip():
            continue
        # 不同检索词可能命中同一字幕的不同部分，分别保存已展示的原文。
        original = c.id
        suffix = 1
        while c.id in ctx.seen and ctx.seen[c.id] != c:
            suffix += 1
            c = replace(c, id=f"{original}-{suffix}")
        line = c.render()
        ctx.seen[c.id] = c
        lines.append(line)
        remaining -= len(line) + 1
    return "\n".join(lines) or "没有匹配字幕"


def make_tool(ctx: ToolContext):
    @tool
    def get_transcript(start: float, end: float) -> str:
        """读取与指定秒数范围重叠的字幕，最多120秒、30段。"""
        source = ctx.cues[ctx.scope.start : ctx.scope.stop] if ctx.scope else ctx.cues
        return show(ctx, interval(source, start, end))

    return get_transcript
