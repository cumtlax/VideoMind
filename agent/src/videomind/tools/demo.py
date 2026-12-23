from langchain_core.tools import tool

from videomind.generation.demo import build_demo
from videomind.tools.state import ToolContext


def make_tool(ctx: ToolContext):
    @tool
    def create_demo(request: str, reuse_previous: bool = False) -> str:
        """生成 HTML 演示。修改上次演示时设 reuse_previous=true，自动沿用未指定的数组或目标值。"""
        previous = None
        if reuse_previous:
            if ctx.memory is None or not any(m.id == "vm-demo" for m in ctx.history):
                raise ValueError("没有可沿用的演示，请明确算法、数组和目标值。")
            previous = ctx.memory.study().get("demo")
        path, state = build_demo(
            request,
            model=ctx.model,
            cues=ctx.cues,
            history=ctx.history,
            index=ctx.index,
            link=ctx.link,
            previous=previous,
        )
        result = f"已生成交互演示，用浏览器打开以下文件：\n{path}"
        return ctx.record_result(result, {"demo": state}, preview="已生成本地演示：" + state["title"])

    return create_demo
