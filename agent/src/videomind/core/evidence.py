"""核验可见来源、任务归属和回看位置。"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from videomind.core import prompts
from videomind.runtime.model import invoke_at
from videomind.runtime.telemetry import report
from videomind.utils import english, parse, strip_references
from videomind.video.media import replay_mark, stamp


class PrefetchedEvidence(HumanMessage):
    """由服务端只读工具构造，不能把用户或历史消息升级为证据。"""


def visible_sources(messages, seen, origins):
    """仅接受本轮成功工具回包中实际送达的完整片段。"""
    results = {
        m.id: m.content
        for m in messages
        if isinstance(m, (ToolMessage, PrefetchedEvidence)) and isinstance(m.content, str)
    }
    return {
        key: item
        for key, item in seen.items()
        if key in origins and item.render() in results.get(origins[key], "")
    }


def clean_answer(text):
    """清理模型正文里的引用标记。转写原始值仍用于逐字核验。"""
    text = re.sub(r"(?m)^\s*\[(?:S|F)\d+(?:-\d+)*\][ \t]*\d+:\d+:\d+.*$", "", text)
    text = strip_references(text)
    text = re.sub(
        r"https?://(?:www\.|m\.)?(?:bilibili\.com/video/|b23\.tv/)\S+",
        "",
        text,
    )
    return text.strip()


def review_evidence(model, stage, rules, payload):
    reply = invoke_at(model, stage, [SystemMessage(content=rules),
                                    HumanMessage(content=json.dumps(payload, ensure_ascii=False))])
    return parse(reply.content, singleton=True)


def validate(data, seen, *, refs=None):
    """整批检查，任一条引用不合格时不发布该草稿。seen 只含实际交给模型的资料。"""
    items = data.get("claims", [data])
    if not isinstance(items, list) or not items:
        raise ValueError("请提供回答及其来源")
    answers, sources = [], []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("sources"), list):
            raise ValueError("缺少来源列表")
        if not item["sources"]:
            if "claims" not in data:
                return "当前证据不足，无法确认。", data
            raise ValueError("每条结论都需要本轮来源")
        answer = item.get("answer")
        if not isinstance(answer, str) or not (answer := clean_answer(answer)):
            raise ValueError("缺少回答正文")
        answers.append(answer)
        for ref in item["sources"]:
            if refs is not None and isinstance(ref, dict):
                bind_frame(ref, seen, refs)
            key = ref.get("id") if isinstance(ref, dict) else None
            if not isinstance(key, str) or key not in seen:
                raise ValueError("引用未知证据")
            if key.startswith("F"):
                if ref.get("quote", "") != "":
                    raise ValueError("图片引用请留空 quote")
            else:
                quote = ref.setdefault("quote", seen[key].text)
                if not isinstance(quote, str) or not quote.strip() or quote not in seen[key].text:
                    raise ValueError("引文与字幕不符")
                literal = re.escape(quote.strip())
                if quote.strip()[0].isdigit():
                    literal = r"(?<!\d)(?<!\d[.,])" + literal
                if quote.strip()[-1].isdigit():
                    literal += r"(?!\d|[.,]\d)"
                if not re.search(literal, seen[key].text):
                    raise ValueError("引文截断了原始数字")
            sources.append(ref)
    return "\n".join(answers), dict(data, sources=sources)


def bind_frame(ref, seen, refs):
    """只有同一任务、同一毫秒且内容匹配的本轮可见原帧，才能替换检索编号。"""
    key = ref.get("id")
    if not isinstance(key, str) or key not in seen:
        return
    meta = refs[key]
    if meta["type"] == "FRAME_DESCRIPTION":
        for candidate, cue in seen.items():
            other = refs[candidate]
            if (
                candidate.startswith("F")
                and other["type"] == "FRAME"
                and all(other[k] == meta[k] for k in ("task_id", "video_id", "start_ms"))
                and seen[key].text.strip()
                and seen[key].text in cue.text
            ):
                ref["id"] = key = candidate
                break
    # 不采信模型填入的图片引文。与工具回包一致的冗余摘录可安全省略。
    quote = ref.get("quote")
    if key.startswith("F") and isinstance(quote, str) and quote in seen[key].text:
        ref.pop("quote")


def _location_claims(items, seen, refs):
    """主题和时间分开。第一条字幕提供坐标，邻句只用于核实主题。"""
    if not isinstance(items, list) or not 1 <= len(items) <= 12:
        raise ValueError("locations 需要 1 到 12 个主题")
    claims = []
    for item in items:
        label = item.get("label") if isinstance(item, dict) else None
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 100 or re.search(r"\d[:：]\d", label):
            raise ValueError("label 只写主题名，分秒由程序添加")
        key = item.get("id")
        if not isinstance(key, str) or key not in seen or refs[key]["type"] not in {"ASR", "SUBTITLE"}:
            raise ValueError("定位需要本轮可见的字幕编号")
        anchor = refs[key]
        # 只补充模型已读过的后续解释。去掉多次搜索返回的重复字幕。
        nearby = {}
        for other in sorted(seen):
            ref = refs[other]
            if (ref["task_id"] == anchor["task_id"] and ref["video_id"] == anchor["video_id"]
                    and ref["type"] == anchor["type"] and 0 <= ref["start_ms"] - anchor["end_ms"] <= 15000):
                nearby.setdefault(ref["start_ms"], other)
        ids = [key, *(nearby[t] for t in sorted(nearby)[:3])]
        claims.append({"answer": " ".join(label.split()), "sources": [{"id": k} for k in ids]})
    return claims


def _location_context(check, ref, ctx, seen):
    check["interval"] = [stamp(ref[k] / 1000).removesuffix(".000") for k in ("start_ms", "end_ms")]
    before = {}
    for k in sorted(seen):
        other = ctx.refs[k]
        if (other["task_id"] == ref["task_id"] and other["video_id"] == ref["video_id"]
                and other["type"] in {"ASR", "SUBTITLE"}
                and 0 <= ref["start_ms"] - other["end_ms"] <= 20000):
            before.setdefault(other["start_ms"], k)
    keys = [before[t] for t in sorted(before)[-4:]]
    check["before"] = {k: seen[k].text for k in keys} if "topic" in check else [seen[k].text for k in keys[-2:]]


def _source_checks(ctx, checked, seen, locations):
    rows = {str(row.id): row for row in ctx.videos()}
    checks = []
    for claim in checked.get("claims", [checked]):
        sources = []
        for ref in claim["sources"]:
            key = ref["id"]
            meta = ctx.refs[key]
            if meta["type"] == "FRAME_DESCRIPTION":
                raise ValueError("画面描述仅供定位，请用 get_frames 核实")
            row = rows.get(meta["video_id"])
            if row is None or str(ctx.check_target(row).task_id) != meta["task_id"]:
                raise ValueError("视频任务已变更，请重新取证")
            if ctx.touched and row.id not in ctx.touched:
                raise ValueError("来源不属于本轮读取的视频")
            sources.append({"id": key, "type": meta["type"], "start_ms": meta["start_ms"],
                            "end_ms": meta["end_ms"], "excerpt": ref.get("quote") or seen[key].text})
        checks.append({"answer": clean_answer(claim["answer"]), "sources": sources})
        if locations:
            checks[-1]["topic"] = checks[-1]["answer"]
            _location_context(checks[-1], ctx.refs[sources[0]["id"]], ctx, seen)
    return checks


def check_answer(model, question, data, ctx, *, mode="standard"):
    """不把无来源的聊天、推演或建议当作视频回答。"""
    en = english(question)
    video_required = mode in {"fact", "visual"} or bool(ctx.requested_video) or (
        mode == "standard" and ctx.current_video_id and re.search(r"视频|片中|原片|字幕|画面|\bvideo\b", question, re.I)
    )
    if "chat" in data:
        if (set(data) != {"chat"} or ctx.pinned is not None or not isinstance(data["chat"], str)
                or ctx.seen or video_required or not clean_answer(data["chat"])):
            raise ValueError("视频回答必须提供本轮来源")
        return clean_answer(data["chat"]), []

    fields = {"knowledge", "opinion", "advice"} & data.keys()
    if len(fields) > 1:
        raise ValueError("只允许一个分析字段")
    field = next(iter(fields), None)
    analysis = ""
    if field:
        if not isinstance(data[field], str) or not (analysis := clean_answer(data[field])):
            raise ValueError("缺少分析正文")
        if "claims" not in data:
            if (ctx.pinned is not None or field == "opinion" or set(data) != {field}
                    or video_required or ctx.seen):
                raise ValueError("视频回答必须提供带来源的 claims")
            return analysis, []

    report("verify")
    seen = {k: ctx.seen[k] for k in ctx.visible or ()}
    locations = "locations" in data
    if locations:
        if set(data) - {"locations", "show_times"}:
            raise ValueError("定位不能与其他回答混用")
        data = {"claims": _location_claims(data["locations"], seen, ctx.refs)}
    elif "location" in data:
        key = data["location"]
        if set(data) != {"location"} or not isinstance(key, str) or key not in seen or not key.startswith("S"):
            raise ValueError("定位需要本轮可见的字幕编号")
        data = {"location": key, "answer": seen[key].text, "sources": [{"id": key}]}
    answer, checked = validate(data, seen, refs=ctx.refs)
    if not checked["sources"]:
        return ("Insufficient evidence to confirm." if en else answer), []
    evidence = [ctx.refs[r["id"]] for r in checked["sources"]]
    checks = _source_checks(ctx, checked, seen, locations)
    if mode == "visual" and any(not any(r["type"] in {"FRAME", "OCR"} for r in c["sources"]) for c in checks):
        raise ValueError("画面问题需要本轮原帧或 OCR 证据")
    if locations:
        timeline = _timeline(ctx, evidence, seen)
        payload = {"question": question, "claims": checks}
        if timeline:
            payload["timeline"] = timeline
        verdict = review_evidence(model, "evidence_review", prompts.CHECK_TOPICS, payload)
        positions = ([c["sources"][0]["id"] for c in checks] if verdict == {"verdict": "supported"}
                     else verdict.get("positions") if set(verdict) == {"positions"} else None)
        if not isinstance(positions, list) or len(positions) != len(checks) or not any(positions):
            raise ValueError("未核实主题位置")
        for key, check in zip(positions, checks, strict=True):
            allowed = {r["id"] for r in check["sources"]} | set(check["before"]) | set(timeline)
            if key is not None and (not isinstance(key, str) or key not in allowed):
                raise ValueError("定位复核引用了范围外的字幕")
        answer, evidence = _positions(checks, positions, ctx, question)
    elif "location" in data:
        answer = _location_answer(checks[0], evidence[0], ctx, seen, en)
        if review_evidence(model, "evidence_review", prompts.CHECK_LOCATION,
                   {"question": question, "claims": checks}) != {"verdict": "supported"}:
            raise ValueError("未核实回看位置")
    elif field == "advice":
        label, heading = ("Video", "Suggested approach") if en else ("视频依据", "我的建议")
        answer = f"**{label}**\n\n{answer}\n\n**{heading}**\n\n{analysis}"
    elif analysis:
        answer = analysis
    if len({r["video_id"] for r in evidence}) > 1:
        raise ValueError(ctx.single_video_notice())
    if locations or "location" in data:
        current = {str(r.id): str(r.task_id) for r in ctx.videos()}
        if any(current.get(r["video_id"]) != r["task_id"] for r in evidence):
            raise ValueError("定位期间视频任务已变更")
    if data.get("show_times") is True and "location" not in data:
        answer = _with_times(answer, evidence, checks, analysis)
    unique = {}
    for ref in evidence:
        key = (ref["video_id"], ref["task_id"], ref.get("segment_id"), ref["type"], ref["start_ms"], ref["end_ms"])
        unique.setdefault(key, ref)
    return answer, list(unique.values())


def _with_times(answer, evidence, checks, analysis):
    def annotated(body, refs):
        times = sorted({(r["start_ms"], r["end_ms"]) for r in refs})
        labels = dict.fromkeys(replay_mark(a / 1000, b / 1000) for a, b in times)
        # 多行 Markdown 的尾行可能是代码围栏或数据行，时间标记另起一段。
        return body + ("\n\n" if "\n" in body else " ") + "(" + ", ".join(labels) + ")"

    if not analysis and len(checks) > 1:
        answer = "\n".join(annotated(c["answer"], c["sources"]) for c in checks)
    else:
        answer = annotated(answer, evidence)
    return answer


def _location_answer(check, ref, ctx, seen, en):
    if ref["type"] not in {"ASR", "SUBTITLE"}:
        raise ValueError("定位需要字幕或语音片段")
    _location_context(check, ref, ctx, seen)
    start, end = check["interval"]
    answer = f"Caption interval: {start}–{end}." if en else f"字幕范围 {start}–{end}。"
    if ref["end_ms"] - ref["start_ms"] > 5000:
        answer += " Exact second unknown." if en else "仅凭这段字幕无法精确到秒。"
    return answer


def _timeline(ctx, evidence, seen):
    timeline = {}
    if ctx.timelines and len({r["task_id"] for r in evidence}) == 1:
        # 仅使用同一任务中已送达的时间线。
        task = evidence[0]["task_id"]
        remaining = set(ctx.timelines.get(task, ()))
        for key in sorted(seen, key=lambda k: (seen[k].start, k)):
            ref = ctx.refs[key]
            if (ref["video_id"] == evidence[0]["video_id"] and ref["task_id"] == task
                    and ref["type"] in {"SUBTITLE", "ASR"} and ref["segment_id"] in remaining):
                timeline[key] = seen[key].text
                remaining.remove(ref["segment_id"])
    return timeline


def _positions(checks, verdict, ctx, question):
    lines, evidence = [], []
    en = english(question)
    for n, check in enumerate(checks):
        key = verdict[n]
        if key is None:
            continue
        ref = ctx.refs[key]
        when = stamp(ref["start_ms"] / 1000).split(".")[0].removeprefix("00:")
        lines.append(f"- {check['topic']} · {'about ' if en else '约 '}{when}")
        evidence.append(ref)
        if key == check["sources"][0]["id"]:
            evidence.extend(ctx.refs[s["id"]] for s in check["sources"][1:])
    if len(lines) != len(checks):
        if not evidence:
            raise ValueError("没有可核实的位置")
        lines.append("Other positions unconfirmed." if en else "其余位置暂未核实。")
    return "\n".join(lines), evidence
