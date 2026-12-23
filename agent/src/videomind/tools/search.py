import re

from langchain_core.tools import tool
from openai import APIError

from videomind.core.runtime import MeteredModel
from videomind.rag.rewrite import rewrite
from videomind.tools.state import ToolContext
from videomind.tools.transcript import show


def search(ctx: ToolContext, query, chapter=0):
    query = query.strip()
    chapter = ctx.restricted or chapter
    if ctx.coverage and chapter:
        raise ValueError("章节定位需要完整时间轴")
    cross = ctx.index.english and re.search(r"[\u4e00-\u9fff]", query)
    follow = ctx.history and re.search(
        r"这个|那个|这一步|这种|它|刚才|上述|这样|为什么呢|^那.{0,10}呢", query
    )
    if query not in ctx.queries:
        rewritten = query
        if (cross or follow) and isinstance(ctx.model, MeteredModel) and ctx.model.remaining > 2:
            try:
                rewritten = rewrite(
                    ctx.model, query, ctx.history if follow else (), english=ctx.index.english
                )
            except (APIError, ValueError):
                if ctx.trace:
                    print("查询改写失败，保留原检索词")
        ctx.queries[query] = rewritten
    rewritten = ctx.queries[query]
    options = {}
    if rewritten != query:
        options["original"] = query
        if ctx.trace:
            print("检索改写", query, "→", rewritten)
    if chapter:
        options["chapter"] = chapter
        if ctx.trace:
            print("限定检索章节", chapter)
    return ctx.index.expand(ctx.index.search(rewritten, **options))


def make_tool(ctx: ToolContext):
    @tool
    def search_video(query: str, chapter: int = 0) -> str:
        """搜索字幕，返回前五条命中和邻近原文。chapter=0 搜索全片，正整数限定章节。"""
        return show(ctx, search(ctx, query, chapter))

    return search_video
