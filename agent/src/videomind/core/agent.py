"""调度快速问答和深度规划，控制每一轮推理和补查。"""

from dataclasses import asdict

from langchain_core.messages import HumanMessage

from videomind.core.answer import check_answer
from videomind.core.context import ContextLimitError
from videomind.core.decision import video_task
from videomind.core.evidence import clean_answer, visible_sources
from videomind.core.planner import Task, plan
from videomind.core.prompts import initial_messages
from videomind.core.runtime import MeteredModel
from videomind.rag.retrieval import Retriever
from videomind.tools.registry import ToolRegistry
from videomind.tools.search import search
from videomind.tools.state import Budget, ToolContext
from videomind.tools.transcript import show


def ask(
    model,
    cues,
    question,
    video=None,
    history=(),
    trace=False,
    scenes=(),
    *,
    index=None,
    strategy="auto",
    memory=None,
    job=None,
    refresh=False,
    link=None,
    book=None,
    coverage="",
    region=None,
    include_evidence=None,
    decision=None,
):
    decision = decision or video_task()
    if include_evidence is None:
        include_evidence = decision.evidence
    if memory is not None:
        memory.answer_evidence = ""
        memory.updates = {}
    if index is None:
        index = Retriever(cues, trace=trace)
    deep = strategy == "deep" or (strategy == "auto" and decision.deep)
    if trace:
        print("问答模式", "规划与审查" if deep else "快速")
    budget = Budget()

    def run_task(question, task=None):
        visual = task.visual if task else decision.visual
        required = set(task.outputs) if task else decision.required
        need_quote = bool(required and decision.evidence)
        if visual and not video:
            return "需要查看画面，请提供视频并开启 --vision。"
        restricted = decision.chapter
        if coverage and restricted:
            return "当前只有部分字幕，章节定位需要完整时间轴。请先输入 /all。"
        scope = index.scope(restricted) if restricted else None
        ctx = ToolContext(
            model=model,
            cues=cues,
            question=question,
            video=video,
            history=history,
            trace=trace,
            index=index,
            budget=budget,
            link=link,
            memory=memory,
            book=book,
            coverage=coverage,
            region=region,
            restricted=restricted,
            scope=scope,
            visual=visual,
            required=required,
            need_quote=need_quote,
            rewrite_followup=bool(history) and decision.recall in ("reference", "follow"),
        )
        return execute(ctx, task, scenes, include_evidence)

    if not deep:
        return run_task(question)
    saved = memory.checkpoint(job) if memory and job and not refresh else None
    if saved:
        tasks = [Task(**row) for row in saved["tasks"]]
        answers = saved["answers"]
        budget = Budget(**saved["budget"])
        memory.updates = saved.get("study", {})
        memory.answer_evidence = saved.get("evidence", "")
        if memory.answer_evidence:
            memory.last_evidence = memory.answer_evidence
        if trace:
            print(f"恢复已完成子任务 {len(answers)}/{len(tasks)}")
    else:
        tasks = plan(model, question, history, english=index.english)
        covered = {output for task in tasks for output in task.outputs}
        if decision.required - covered or (decision.visual and not any(t.visual for t in tasks)):
            tasks = [Task(question, question, decision.visual, sorted(decision.required))]
        answers = []

    def checkpoint():
        if memory and job:
            memory.store(
                job,
                {
                    "tasks": [asdict(t) for t in tasks],
                    "answers": answers,
                    "budget": asdict(budget),
                    "study": memory.updates,
                    "evidence": memory.answer_evidence,
                },
            )

    checkpoint()
    for n, task in enumerate(tasks, 1):
        if n <= len(answers):
            continue
        if trace:
            print(f"计划 {n}/{len(tasks)}", task.question, "检索词", task.query)
        result = run_task(task.question, task)
        answers.append(f"{n}. {clean_answer(task.question)}\n{result}")
        checkpoint()
    return "\n\n".join(answers)


def execute(ctx: ToolContext, task, scenes, include_evidence):
    """仅负责模型往返、协议检查、停止条件和一次定向补查。"""
    model, budget, trace = ctx.model, ctx.budget, ctx.trace
    registry = ToolRegistry(ctx)
    chat = model.bind_tools(registry.tools)
    messages = initial_messages(ctx, task, scenes)
    seen, pictures, images = ctx.seen, ctx.pictures, ctx.images
    results, tool_errors = ctx.results, ctx.tool_errors
    visible = {}
    revised = False
    stalled = 0
    for step in range(5 if task else 6):
        before = (len(seen), len(results))
        finish = stalled >= 2 or budget.tools <= 0 or step == (4 if task else 5)
        if isinstance(model, MeteredModel):
            if model.remaining <= 0 and (results or tool_errors):
                break
            finish = finish or model.remaining <= 1
        if finish:
            messages.append(
                HumanMessage(
                    content="停止工具调用。仅用已取得的证据输出最终 JSON。"
                    "已完成的概括或演示用 results 引用本轮 R 编号，其他回答使用 answer/sources。"
                )
            )
        try:
            client = model if finish else chat
            reply = client.invoke(messages)
        except ContextLimitError as exc:
            if results:
                return f"{exc}\n以下为已完成的工具结果，可能未覆盖全部要求。\n" + ctx.deliver(
                    list(results), partial=True
                )
            raise
        if isinstance(client, MeteredModel):
            visible.update(visible_sources(client.last_input, seen, pictures))
        else:
            visible.update(seen)
        ids = [call.get("id") for call in reply.tool_calls]
        if reply.invalid_tool_calls or any(not i or not i.strip() for i in ids) or len(ids) != len(set(ids)):
            # 不把残缺的工具请求再发回接口，避免协议错误或重复执行。
            messages.append(
                HumanMessage(content="工具请求格式无效，请重新生成参数正确且编号唯一的工具调用。")
            )
            continue
        messages.append(reply)
        if not reply.tool_calls:
            citations = []
            outcome = check_answer(reply, ctx, task, visible, messages, citations)
            if isinstance(outcome, str):
                details = "\n".join(dict.fromkeys(citations))
                if details and ctx.memory is not None:
                    ctx.memory.answer_evidence = "\n\n".join(filter(None, (ctx.memory.answer_evidence, details)))
                    ctx.memory.last_evidence = ctx.memory.answer_evidence
                if include_evidence and details:
                    return outcome + "\n" + details
                return outcome
            if outcome is None:
                continue
            reason, query = outcome
            if trace:
                print("审查未通过", reason)
            if revised or step == 4 or finish:
                return "证据不足或审查未通过，无法确认。"
            revised = True
            if trace:
                print("定向补查", query)
            extra = show(ctx, search(ctx, query))
            messages.append(
                HumanMessage(
                    content=f"只保留已经有证据的原话或结论，删除无法支持的推断。缺陷不得用于删去已被支持的事实。\n审查反馈及补查材料：\n{reason}\n{extra}",
                    id="vm-retrieval",
                )
            )
            continue
        if finish:
            break
        for call in reply.tool_calls:
            messages.append(registry.invoke(call))
        stalled = stalled + 1 if (len(seen), len(results)) == before else 0
        if images:
            messages.append(HumanMessage(content=images.copy(), id="vm-frames"))
            images.clear()
    if results:
        return "达到调用上限，以下为已完成的工具结果，可能未覆盖全部要求。\n" + ctx.deliver(
            list(results), partial=True
        )
    return "\n\n".join(["达到调用上限，当前证据不足，无法确认。", *tool_errors.values()])
