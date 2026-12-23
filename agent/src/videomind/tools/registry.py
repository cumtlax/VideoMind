"""按当前请求开放工具，统一处理额度、重复调用与工具错误。"""

import json

from langchain_core.messages import ToolMessage
from openai import APIError

from videomind.tools import demo, frames, search, summary, transcript
from videomind.tools.state import ToolContext


class ToolRegistry:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self.executed = set()
        factories = [search, transcript]
        if not ctx.visual or ctx.required:
            factories.extend([summary, demo])
        if ctx.video:
            factories.append(frames)
        self.tools = [module.make_tool(ctx) for module in factories]
        self.by_name = {t.name: t for t in self.tools}

    def invoke(self, call):
        budget, trace = self.ctx.budget, self.ctx.trace
        tool_errors = self.ctx.tool_errors
        allowed = budget.tools > 0
        if allowed:
            budget.tools -= 1
        if trace:
            print("工具", call["name"], call["args"])
        try:
            identity = (call["name"], json.dumps(call["args"], sort_keys=True))
            if not allowed:
                result = "工具额度已用完，请输出已有证据或拒答"
            elif identity in self.executed:
                result = "这次调用已执行，没有新证据。请更换查询或结束回答。"
            else:
                self.executed.add(identity)
                result = self.by_name[call["name"]].invoke(call["args"])
                tool_errors.pop(call["name"], None)
        except (KeyError, TypeError, ValueError) as exc:
            if call["name"] in ("summarize_video", "create_demo"):
                result = f"{call['name']} 未完成。{exc}"
                tool_errors[call["name"]] = result
            else:
                result = "工具或参数无效，请核对后调整。"
        except (APIError, OSError) as exc:
            if call["name"] not in ("summarize_video", "create_demo"):
                raise
            result = f"{call['name']} 未完成，模型请求或文件操作失败（{type(exc).__name__}）。"
            tool_errors[call["name"]] = result
        if trace:
            print(result)
        return ToolMessage(content=result, tool_call_id=call["id"])
