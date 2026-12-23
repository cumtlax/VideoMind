"""核验本轮模型输出。成功返回文本，否则给出定向补查信息。"""

from langchain_core.messages import HumanMessage

from videomind.core.evidence import validate
from videomind.core.reviewer import critique
from videomind.utils.parsing import parse


def check_answer(reply, ctx, task, visible, messages, citations):
    visual, need_quote = ctx.visual, ctx.need_quote
    question, link, pictures = ctx.question, ctx.link, ctx.pictures
    results, required, tool_errors = ctx.results, ctx.required, ctx.tool_errors
    model, trace = ctx.model, ctx.trace

    def verify(draft):
        # 审查器收窄答案时只交付最终通过校验的引用。
        citations.clear()
        return validate(draft, visible, link, question, citations=citations)

    try:
        raw = parse(reply.content)
        if "results" in raw:
            extra = ""
            if visual or need_quote:
                extra, checked = verify(raw)
                if not checked["sources"] or (
                    visual and not any(s["id"] in pictures for s in checked["sources"])
                ):
                    raise ValueError("需要引用本轮实际取得的证据，画面问题必须引用截图")
                if need_quote and not any(s["id"].startswith("S") for s in checked["sources"]):
                    raise ValueError("缺少字幕原文")
            return ctx.deliver(raw["results"], extra=extra)
        if results or (required and not tool_errors):
            raise ValueError("请完成所需工具调用，用 results 数组交付实际生成的 R 编号")
        answer, data = verify(raw)
        if visual and data["sources"] and not any(s["id"] in pictures for s in data["sources"]):
            raise ValueError("需要引用本轮实际取得的画面")
        if not task:
            return "\n\n".join([answer, *tool_errors.values()])
        if not data["sources"]:
            raise ValueError("缺少证据")
    except (ValueError, TypeError) as exc:
        if not task or results or required:
            messages.append(HumanMessage(content=f"格式或引用无效，请核对并重答。{exc}"))
            return None
        issue = (str(exc), task.question)
    else:
        issue = critique(model, task, data, visible, pictures)
        if isinstance(issue, dict):
            try:
                partial, checked = verify(issue)
                if visual and not any(s["id"] in pictures for s in checked["sources"]):
                    raise ValueError("缺少视觉证据")
                return partial + "\n已删去证据未直接支持的推断。"
            except (ValueError, TypeError):
                issue = ("审查器收窄后的答案引用仍无效", task.question)
        if isinstance(issue, list):
            kept = issue
            if kept:
                try:
                    partial, checked = verify({"claims": kept})
                except (TypeError, ValueError):
                    pass
                else:
                    if not visual or any(s["id"] in pictures for s in checked["sources"]):
                        return partial + "\n部分结论证据不足，已省略。"
            issue = ("全部结论未通过审查", task.question)
        if issue is None:
            if trace:
                print("审查通过")
            return answer
    return issue
