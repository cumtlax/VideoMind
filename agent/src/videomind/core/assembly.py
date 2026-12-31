"""按原顺序整合已核实的结果，不从其他子题借用证据。"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.core import prompts
from videomind.core.claims import quantities, values
from videomind.core.planner import explicit_targets, missing_facts
from videomind.runtime.model import MeteredModel, invoke_at
from videomind.runtime.telemetry import item_scope, report
from videomind.utils import english, parse


def integrate_answers(answers, first, count, en=False, uncertain=()):
    """按题号装配已核验正文，缺项显式标注，不让二次生成引入额外事实。"""
    slots = {}
    for number, text in answers:
        if not first <= number < first + count:
            raise ValueError("回答编号超出范围")
        text = text.strip()
        if text:
            slots.setdefault(number, set()).add(text)
    lines = []
    for number in range(first, first + count):
        choices = slots.get(number, set())
        if number in uncertain:
            text = "Could not reconcile this answer." if en else "这一项未通过一致性检查，暂时无法确认。"
        elif len(choices) == 1:
            text = next(iter(choices))
        elif not choices:
            text = "Insufficient evidence." if en else "这一项暂无可核实的答案。"
        else:
            text = "Conflicting results." if en else "这一项的结果不一致，暂时无法确认。"
        lines.append(f"{number}. {text}")
    return "\n".join(lines)


def review_items(model, prefix, items, answers, cache=None):
    """每批只审查遗漏和相互矛盾。失败时保留已独立验证的结果。"""
    flagged = set()
    prompt = SystemMessage(content=prompts.CONSISTENCY)
    for start in range(0, len(answers), 8):
        if isinstance(model, MeteredModel) and not model.remaining:
            break
        batch = answers[start : start + 8]
        rows = [
            {"id": n, "question": items[start + i], "answer": text} for i, (n, text) in enumerate(batch)
        ]
        payload = json.dumps({"instruction": prefix, "pairs": rows}, ensure_ascii=False)
        if len(payload) > 12000:
            continue
        if cache is not None and payload in cache:
            flagged.update(cache[payload])
            continue
        report("verify")
        try:
            result = parse(
                invoke_at(model, "consistency", [prompt, HumanMessage(content=payload)]).content
            )
        except (ValueError, OpenAIError, OSError):
            continue
        ids = result.get("issues")
        if isinstance(ids, list) and all(type(n) is int and n in dict(batch) for n in ids):
            flagged.update(ids)
            if cache is not None:
                cache[payload] = tuple(ids)
    return flagged


def _grounded_comparison(answer, basis, facts):
    if not isinstance(basis, dict) or set(basis) != {str(n) for n in facts}:
        return False
    for n, text in facts.items():
        quote = basis[str(n)]
        if not isinstance(quote, str) or not quote.strip() or quote not in text:
            return False
    # 有明确归属的数字只能由该片支持。多个目标共用一句时再由语义核验检查条件。
    for clause in re.split(r"[。；;，\n]|,(?!\d)", answer):
        named = explicit_targets(clause)
        if set(named) - facts.keys():
            return False
        quotes = "\n".join(basis[str(n)] for n in (named or facts.keys()))
        # 列举多个视频编号时，后续编号也不属于事实数值。
        if len(named) > 1:
            clause = re.sub(r"(?:视频|\bvideos?)\s*#?\d+(?:\s*(?:和|与|、|及|and|&)\s*\d+)+",
                            "", clause, flags=re.IGNORECASE)
        if quantities(clause) - quantities(quotes) or values(clause) - values(quotes):
            return False
    return True


def synthesize(model, question, facts, *, draft=None):
    """只允许对逐片已核实的事实进行有标记的归纳。"""
    en = english(question)
    fallback = "Comparison unavailable." if en else "暂时无法完成归纳。"
    if len(facts) < 2:
        return "Insufficient sources to compare." if en else "可核实的视频不足两段，暂时无法比较。"
    payload = json.dumps({"question": question, "verified": facts}, ensure_ascii=False)
    try:
        if not (draft and isinstance(draft.get("analysis"), str) and draft["analysis"].strip()
                and _grounded_comparison(draft["analysis"], draft.get("basis"), facts)):
            report("respond")
            draft = parse(invoke_at(model, "synthesis", [
                SystemMessage(content=prompts.SYNTHESIS), HumanMessage(content=payload),
            ]).content)
        answer = draft.get("analysis")
        if not isinstance(answer, str) or not answer.strip():
            return fallback
        if not _grounded_comparison(answer, draft.get("basis"), facts):
            return fallback
        report("verify")
        check = parse(
            invoke_at(
                model,
                "synthesis_review",
                [
                    SystemMessage(content=prompts.CHECK_SYNTHESIS),
                    HumanMessage(content=payload),
                    HumanMessage(content=json.dumps(draft, ensure_ascii=False)),
                ],
            ).content
        )
        if check == {"supported": True}:
            return ("Synthesis\n" if en else "综合分析（归纳）\n") + answer.strip()
    except (ValueError, OpenAIError, OSError):
        pass
    return fallback


def render_outputs(ctx, question):
    extras = []
    for item in ctx.visualizations:
        label = "Illustrative example" if english(question) else "动态示例"
        title = " ".join(item["title"].split())
        extras.append(f"{label} · {title}")
    if ctx.summary_slots:
        lines = []
        en = english(question)
        for i, row in enumerate(ctx.videos(), 1):
            if row.id not in ctx.summary_slots:
                continue
            body = ctx.summary_slots[row.id] or ("Summary unavailable." if en else "暂时无法概括。")
            label = f"Video {i}" if en else f"视频 {i}"
            title = " ".join(row.title.split())
            heading = f"{label} · {title[:36]}{'…' if len(title) > 36 else ''}"
            lines.append(f"## {heading}\n\n{body}" if "\n\n" in body else f"{heading}\n{body}")
        if lines:
            return "\n\n".join([*lines, *extras])
    return (
        "\n".join([*ctx.summaries, *extras])
        or ctx.notice
        or (
            "Unable to verify this item."
            if english(question)
            else "现有资料未能核实这一项。"
            if ctx.subtask
            else "本轮未取得可核实的回答，请缩小问题范围。"
        )
    )


def _compatible(model, question, first, extra):
    """补查只能添加不冲突的事实，不能借补查静默覆盖原有结果。"""
    try:
        raw = invoke_at(model, "consistency", [
            SystemMessage(content=prompts.CHECK_SUPPLEMENT),
            HumanMessage(content=json.dumps({"question": question, "first": first, "extra": extra},
                                            ensure_ascii=False)),
        ])
        return parse(raw.content) == {"compatible": True}
    except (OpenAIError, ValueError, OSError):
        return False


def combine_videos(model, parent, videos, comparison, results, supplement, evidence):
    en = english(parent.question)
    facts, sources, conflicts = {}, {}, set()
    titles = {n: videos[n - 1].title for n in comparison}

    def accept(n, agent, answer):
        row = videos[n - 1]
        if not answer.strip() or not agent.evidence or not all(
            r["video_id"] == str(row.id) and r["task_id"] == str(row.task_id) for r in agent.evidence
        ):
            return
        if n in facts:
            if answer.strip() == facts[n]:
                return
            if not _compatible(model, comparison[n], facts[n], answer):
                conflicts.add(n)
                del facts[n]
                return
        facts[n] = "\n".join(filter(None, (facts.get(n), answer.strip())))
        sources.setdefault(n, []).extend(agent.evidence)

    for n, (agent, answer) in zip(comparison, results, strict=True):
        accept(n, agent, answer)
    draft = {}
    gaps = missing_facts(model, parent.question, titles, facts, draft=draft)
    if isinstance(model, MeteredModel) and model.remaining >= 5:
        for n, query in comparison.items():
            if n not in facts:
                gaps.setdefault(n, query)
    for n, query in gaps.items():
        row = videos[n - 1]
        if row.status != "READY" or (isinstance(model, MeteredModel) and model.remaining < 5):
            continue
        agent, answer, pending = supplement(list(comparison).index(n), row.id, query)
        if not pending:
            accept(n, agent, answer)

    lines = []
    for n, title in titles.items():
        row = videos[n - 1]
        parent.touched.add(row.id)
        if n in facts:
            body = facts[n]
            refs = {json.dumps(r, sort_keys=True, default=str): r for r in sources[n]}
            evidence.extend(dict(r, item=n) for r in refs.values())
            parent.comparison_notes[str(row.id)] = {"task": str(row.task_id), "answer": body[:1600]}
        elif n in conflicts:
            body = "Could not reconcile the evidence." if en else "两次取证未能确认一致，暂不采用这部分结论。"
        else:
            body = "Insufficient evidence." if en else "本片所问内容暂未核实。"
        lines.append(f"{'Video' if en else '视频'} {n} · {title}\n{body}")
    if len(facts) == len(titles):
        # 补查后原草稿不再有效，必须基于更新后的事实重新综合。
        lines.append(synthesize(model, parent.question, facts, draft=None if gaps else draft))
    else:
        lines.append("Incomplete coverage. Only verified results are shown." if en
                     else "部分视频缺少可核实的资料，仅列出逐片结果，暂不做跨片归纳。")
    return "\n\n".join(lines)


def combine_items(model, question, prefix, items, first, results, evidence):
    answers = [(first + i, text) for i, (_, text) in enumerate(results)]
    cache = {}
    uncertain = review_items(model, prefix, items, answers, cache)
    revised = set()
    for partial in (False, True):
        changed = set()
        for number in sorted(uncertain):
            idx = number - first
            agent, draft = results[idx]
            if partial and not agent.evidence:
                continue
            with item_scope(number):
                if partial:
                    repaired = agent._repair(agent.context.question, partial=True)
                    if repaired:
                        label = "Partial answer" if english(question) else "部分核实"
                        repaired = f"（{label}）{repaired}"
                else:
                    peers = [t[:250] for n, t in answers if n != number]
                    repaired = agent._repair(agent.context.question, draft, peers)
            if repaired:
                answers[idx] = (number, repaired)
                changed.add(number)
        if changed:
            revised.update(changed)
            uncertain -= changed
            uncertain.update(review_items(model, prefix, items, answers, cache))
    for i, (agent, _) in enumerate(results, first):
        if i in uncertain or i in revised:
            agent.context.visualizations.clear()
        if i not in uncertain:
            evidence.extend(dict(ref, item=i) for ref in agent.evidence)
    return integrate_answers(answers, first, len(items), english(question), uncertain)
