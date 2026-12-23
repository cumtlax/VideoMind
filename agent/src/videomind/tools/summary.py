from langchain_core.tools import tool

from videomind.generation.overview import summarize
from videomind.tools.state import ToolContext
from videomind.video.chapters import ChapterBook


def make_tool(ctx: ToolContext):
    @tool
    def summarize_video(request: str, chapter: int = 0, outline: bool = False) -> str:
        """概括视频。默认全片，目录或逐章摘要用 outline=true，指定章节用 chapter=正整数。"""
        if chapter < 0 or (chapter and outline):
            raise ValueError("请单独指定正整数章号或选择目录。")
        mode = -1 if outline else chapter
        if ctx.coverage and mode:
            raise ValueError("完整章节目录尚不可用，请输入 /all 完成转写。")
        if mode in ctx.summary_keys:
            key = ctx.summary_keys[mode]
            return f"[{key}]\n本任务已生成该结果，请复用编号。"
        preview = None
        if mode:
            if ctx.book is None:
                ctx.book = ChapterBook(ctx.cues, link=ctx.link, trace=ctx.trace)
            overview = ctx.book.outline(ctx.model, chapter or None)
            if outline:
                preview = f"已生成 {len(ctx.book.chapters)} 章的目录和摘要，按编号交付。"
        elif ctx.coverage:
            overview = summarize(
                ctx.model,
                ctx.cues,
                f"{ctx.coverage}。只概括这些已处理的片段，不推断其他部分。{request}",
                ctx.history,
                ctx.link,
                ctx.trace,
            )
        elif ctx.book is not None:
            overview = ctx.book.overview(ctx.model, request, ctx.history)
        else:
            overview = summarize(ctx.model, ctx.cues, request, ctx.history, ctx.link, ctx.trace)
        state = {"summary": overview.brief} if not mode and overview.evidence and overview.complete else {}
        if chapter:
            state["chapter"] = ctx.book.focus(chapter, overview.title)
        response = ctx.record_result(overview.brief, state, overview.evidence, preview)
        ctx.summary_keys[mode] = next(reversed(ctx.results))
        return response

    return summarize_video
