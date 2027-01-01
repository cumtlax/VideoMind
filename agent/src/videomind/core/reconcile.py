"""只有本轮已核实的证据可以纠正旧答。历史内容只用于定位争议。"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.core import prompts
from videomind.core.claims import quantities, values
from videomind.runtime.model import invoke_at
from videomind.runtime.telemetry import report
from videomind.utils import english, parse


def _references(agent):
    ctx = agent.context
    refs = agent.evidence
    if not refs or len({(r["video_id"], r["task_id"]) for r in refs}) != 1:
        return []
    return [
        {"type": r["type"], "ms": r["start_ms"], "text": ctx.seen[k].text[:1200]}
        for k, r in ctx.refs.items()
        if k in (ctx.visible or ()) and r in refs and r["type"] in {"SUBTITLE", "ASR", "FRAME", "OCR"}
    ][:8]


def _candidates(history, refs, answer, requested, proposed):
    video, task = refs[0]["video_id"], refs[0]["task_id"]
    segments = {r.get("segment_id") for r in refs} - {None}
    recent = []
    for turn in reversed(history.visible_turns):
        if turn.invalidated or len(turn.scope) != 1 or str(turn.scope[0]) != video:
            continue
        prior = [r for r in turn.evidence if r.get("video_id") == video and r.get("task_id") == task]
        if not prior:
            continue
        overlap = any(r.get("segment_id") in segments for r in prior)
        if requested or str(turn.id) == proposed or (overlap and _changed(turn.answer, answer)):
            recent.append((str(turn.id), turn.answer[:1200]))
    if history.last_comparison:
        _, sections = history.last_comparison
        section = sections.get(video, {})
        old = section.get("answer", "")
        if old and section.get("task") == task and (requested or _changed(old, answer)):
            # 单片纠正不能删掉比较轮次中其他视频的记忆，预留一个争议位置。
            recent.insert(3, (None, old))
    return recent[:4]


def _changed(old, new):
    for extract in (quantities, values):
        left, right = extract(old), extract(new)
        if left - right and right - left:
            return True
    return False


_ATTRIBUTION = re.compile(r"你(?:刚才|之前|此前|上次|刚刚|上轮)(?:说|提到|回答|写|的回答)|你(?:说过|提到过)")
_ADMISSION = re.compile(r"我(?:刚才|之前|此前|上次|上轮|上一条回答中).{0,24}?(?:说错|定位错|有误|弄错|搞错|说过|回答错|写错|判断错)")
_NUMERIC = re.compile(r"(?<![\d.])(?:\d{1,2}:\d{2}(?::\d{2})?|\d+(?:\.\d+)?\s*(?:%|秒|分钟|小时|瓦|度|帧|克|元))")


def premise_note(question, answers):
    """只核对原回答中是否出现该数值，不能由缺失推断视频里也没有。"""
    if not _ATTRIBUTION.search(question):
        return ""
    def marks(text):
        return {re.sub(r"\s+", "", m[0]).removeprefix("00:") if m[0].count(":")==2
                else re.sub(r"\s+", "", m[0]) for m in _NUMERIC.finditer(text)}
    first = re.split(r"[？?。]", question, maxsplit=1)[0]
    quoted = marks(first)
    if not quoted or quoted <= marks("\n".join(answers)):
        return ""
    return "当前可核对的历史回答中，未找到你转述的全部数值或时间。"


def check_premise(agent, history, answer):
    """未核实的历史归因不触发认错或删除历史；保留本轮独立结论。"""
    ctx = agent.context
    if (ctx.pinned or ctx.subtask or not history.policy.enabled() or not _ATTRIBUTION.search(ctx.question)
            or agent.plan.mode not in {"fact", "visual", "standard"} or len(ctx.scope()) != 1):
        return answer
    row = ctx.select(str(ctx.scope()[0]))
    earlier = [t.answer for t in history.visible_turns if not t.invalidated
               and any(r.get("video_id") == str(row.id) and r.get("task_id") == str(row.task_id)
                       for r in t.evidence)]
    earlier.append(history.comparison_section(row))
    note = premise_note(ctx.question, earlier)
    if not note:
        return answer
    # 只替换自我归因的短句。不能用旧问中的数字生成新的事实或作废旧记录。
    parts = re.split(r"(?<=[。！？；\n])", answer)
    clean = []
    for part in parts:
        admission = _ADMISSION.search(part)
        if admission:
            part = part[:admission.start()].rstrip("，, ") + re.sub(
                r"^[^，,。！？；\n]*[，,。！？；\n]?", "", part[admission.end():], count=1)
        if part.strip():
            clean.append(part)
    if not agent.evidence or not clean:
        agent.evidence = []
        return note + " 本轮也未取得足够的原片证据，暂时无法确认。"
    body = "".join(clean).strip()
    updated = note + "\n\n" + body
    return body if agent.limits.error(updated) else updated


def reconcile(agent, history, answer):
    proposed, agent.correction = agent.correction, None
    ctx = agent.context
    if (ctx.pinned or ctx.subtask or agent.plan.mode not in {"fact", "visual", "standard"}
            or not agent.model.remaining or not history.policy.enabled()):
        return answer
    sources = _references(agent)
    if not sources:
        return answer
    requested = agent.plan.recheck
    prior = _candidates(history, agent.evidence, answer, requested, proposed)
    if not prior:
        return answer
    payload = {"question": ctx.question, "prior": {i: s for i, (_, s) in enumerate(prior, 1)},
               "current": answer, "sources": sources}
    try:
        report("verify")
        result = parse(invoke_at(agent.model, "reconcile", [
            SystemMessage(content=prompts.RECONCILE),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
        ]).content)
    except (ValueError, OSError, OpenAIError):
        return answer
    index = result.get("index")
    if type(index) is not int or not 1 <= index <= len(prior):
        return answer
    turn_id, original = prior[index-1]
    old, new = result.get("old"), result.get("new")
    if not all(isinstance(s, str) and 2 <= len(s.strip()) <= 160 and s in body
               for s, body in ((old, original), (new, answer))) or old.strip() == new.strip():
        return answer
    en = english(ctx.question)
    if result.get("relation") == "conflict":
        if (turn_id and result.get("replace") is True and len(original) < 1200
                and not answer.startswith(("（部分核实）", "Partial answer:"))):
            agent.correction = turn_id
        prefix = "**Correction based on the video**" if en else "**更正此前的说法**"
    elif (result.get("relation") == "different" and requested and not agent.limits.spatial
          and (quantities(old) or values(old)) and (quantities(new) or values(new))):
        prefix = ("**The two results use different conditions.**" if en
                  else "**两次结果的条件不同，不能直接比较。**")
    else:
        return answer
    updated = prefix + "\n\n" + answer
    return answer if agent.limits.error(updated) else updated
