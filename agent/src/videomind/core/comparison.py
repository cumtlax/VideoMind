"""短片完整口述已送达时，按字段提取、逐项核实，避免重复调用工具。"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.core import prompts
from videomind.core.claims import (
    approved_indices,
    check_numbers,
    stage_candidates,
    validate_claim,
)
from videomind.core.constraints import OutputLimits
from videomind.core.facts import bind_fact, measurements, requested_units
from videomind.rag.tokenization import keywords
from videomind.runtime.model import invoke_at
from videomind.runtime.telemetry import report
from videomind.utils import parse
from videomind.video.media import replay_mark


def _call(model, stage, rules, payload):
    message = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    raw = invoke_at(model, stage, [SystemMessage(rules), HumanMessage(message)])
    return parse(raw.content)


def _claims(rows, cues, question):
    seen = {c.id: c for c in cues.values()}
    for row in rows:
        if not isinstance(row, dict):
            continue
        field, text, ids = row.get("field"), row.get("text"), row.get("ids")
        if isinstance(ids, list):
            ids = [
                int(i)
                if isinstance(i, str) and re.fullmatch("[1-9][0-9]{0,3}", i)
                else i
                for i in ids
            ]
        if not (
            isinstance(field, str)
            and 0 < len(field.strip()) <= 24
            and isinstance(text, str)
            and 0 < len(text.strip()) <= 260
            and isinstance(ids, list)
            and 1 <= len(ids) <= 10
            and all(type(i) is int and i in cues for i in ids)
        ):
            continue
        sources = [cues[i] for i in sorted(set(ids))]
        claim = {
            "answer": text,
            "sources": [{"id": c.id, "quote": c.text} for c in sources],
        }
        try:
            fact = bind_fact(row, sources)
            check_numbers(field, [c.text for c in sources])
            answer = validate_claim(claim, seen, question)
        except ValueError:
            continue
        yield " ".join(field.split()), " ".join(answer.split()), sources, fact


def _literal_candidates(question, cues, rows):
    """只补原句能直接定位的阶段用时或用户明确点名的单位，不推断缺失量。"""
    positions = {cue.id: i for i, cue in cues.items()}
    for claim in stage_candidates(question, {c.id: c for c in cues.values()}):
        yield {
            "field": "阶段用时",
            "text": claim["answer"],
            "ids": [positions[r["id"]] for r in claim["sources"]],
        }
    requested = requested_units(question)
    if not requested:
        return
    for i, cue in cues.items():
        for clause in re.split("[，。；;]", cue.text):
            units = measurements(clause)
            timed = re.search(
                r"(?:耗时|用时|历时|需要).{0,4}\d+(?:分钟|秒|小时)", clause
            )
            if not (
                any(u in requested for _, u in units) or timed and "多久" in question
            ):
                continue
            if any(
                isinstance(r, dict)
                and isinstance(r.get("ids"), list)
                and i in r["ids"]
                and isinstance(r.get("text"), str)
                and units
                and units <= measurements(r["text"])
                for r in rows
            ):
                continue
            text, ids = clause, [i]
            if (
                i > 1
                and cue.text.startswith(clause)
                and 0 <= cue.start - cues[i - 1].end <= 0.5
            ):
                tail = re.split("[，。；;]", cues[i - 1].text.rstrip("，。；;"))[-1]
                if tail and len(tail) <= 18 and not measurements(tail):
                    text = tail + clause
                    ids.insert(0, i - 1)
            yield {"field": "原文数据", "text": text, "ids": ids}


def record_coverage(ctx, verified, rejected):
    """按字段记录下一步；完整读取口述也可能有尚未查看的画面依据。"""
    screens = [
        cue.text
        for k, cue in ctx.seen.items()
        if ctx.refs[k]["type"] in {"OCR", "FRAME_DESCRIPTION"}
    ]
    for label in ctx.dimensions:
        if label in verified:
            status = "verified"
        elif any(label.casefold() in text.casefold() for text in screens):
            status = "visual_pending"
        elif label in rejected:
            status = "rejected"
        else:
            status = "not_found"
        ctx.field_status[label] = status


def _review_payload(question, candidates):
    """同一个片段只传一次。不同片段即使文本相同，也保留各自的编号。"""
    facts, passages = {}, {}
    for i, (field, text, sources, fact) in enumerate(candidates, 1):
        passages.update((c.id, c.text) for c in sources)
        item = {"field": field, "text": text, "sources": [c.id for c in sources]}
        if fact:
            item["fact"] = fact.evidence()
        facts[i] = item
    return {"question": question, "facts": facts, "passages": passages}


def _extract_rows(model, ctx, question, payload):
    report("respond")
    limits = (
        ctx.parent_request.limits if ctx.parent_request else OutputLimits.read(question)
    )
    table = limits.table and ctx.dimensions
    if table:
        payload.pop("focus", None)
        cells = _call(model, "comparison_extract", prompts.EXTRACT_CELLS, payload)
        rows = []
        for key in ctx.dimensions:
            cell = cells.get(key)
            choices = cell[:2] if isinstance(cell, list) else [cell]
            rows.extend(
                dict(item, field=key) for item in choices if isinstance(item, dict)
            )
    else:
        rows = _call(model, "comparison_extract", prompts.EXTRACT_FIELDS, payload).get(
            "facts"
        )
    return rows, table


def extract_facts(model, ctx, focus):
    """返回 None 表示需要走常规工具流程。只在单片、原任务的完整短口述上使用。"""
    speech = [
        c for k, c in ctx.seen.items() if ctx.refs[k]["type"] in {"SUBTITLE", "ASR"}
    ]
    if (
        len(speech) < 2
        or len(ctx.touched) != 1
        or len({ctx.refs[c.id]["task_id"] for c in speech}) != 1
        or {ctx.refs[c.id]["video_id"] for c in speech}
        != {str(video) for video in ctx.touched}
        or not any(re.search("[一-鿿]", c.text) for c in speech)
    ):
        return None
    cues = dict(enumerate(speech, 1))
    question = ctx.comparison_request
    terms = {w for w in keywords(question) if len(w) >= 2}
    visual_match = any(
        ctx.refs[k]["type"] in {"OCR", "FRAME_DESCRIPTION"}
        and len(keywords(c.text) & terms) >= 2
        for k, c in ctx.seen.items()
    )
    payload = {
        "request": question,
        "focus": focus,
        "columns": ctx.dimensions,
        "speech": {i: c.text for i, c in cues.items()},
    }
    try:
        rows, table = _extract_rows(model, ctx, question, payload)
        if not isinstance(rows, list) or len(rows) > 32:
            return None
        if not table:
            rows = [*rows, *_literal_candidates(question, cues, rows)]
        if not rows:
            # 没有口述命中且有画面线索时继续走工具流程。
            record_coverage(ctx, set(), set())
            return None if visual_match else ("", [])
        candidates = list(_claims(rows, cues, question))[:16]
        if not candidates:
            return None
        report("verify")
        check = _call(
            model,
            "comparison_review",
            prompts.REVIEW_FIELDS,
            _review_payload(question, candidates),
        )
        keep = approved_indices(check.get("keep"), len(candidates))
    except (ValueError, OpenAIError, OSError):
        return None

    lines, refs, selected = [], {}, set()
    emitted = set()
    for i in keep:
        field, text, sources, fact = candidates[i]
        if table and field in selected:
            continue
        identity = fact or (field, text, tuple(c.id for c in sources))
        if identity in emitted:
            continue
        emitted.add(identity)
        marks = ", ".join(dict.fromkeys(replay_mark(c.start, c.end) for c in sources))
        selected.add(field)
        label = (
            field
            if table or not field.isascii()
            else (ctx.dimensions[0] if len(ctx.dimensions) == 1 else "")
        )
        if not label:
            # 回退标签只摘录用户明确询问的字段，不按领域翻译模型键名。
            asked = re.search(
                r"(?:各|每)(?:片|段|个|款|项)([\u4e00-\u9fff]{2,10}?)多少", question
            )
            if asked and measurements(text):
                label = asked[1]
        line = (f"{label}：" if label else "") + f"{text} ({marks})"
        if table:
            ctx.verified_cells[field] = line
        lines.append(line)
        refs.update((c.id, ctx.refs[c.id]) for c in sources)
    record_coverage(ctx, selected, {field for field, _, _, _ in candidates} - selected)
    if not lines and visual_match:
        return None
    return "\n".join(dict.fromkeys(lines)), list(refs.values())
