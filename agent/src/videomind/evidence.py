"""校验本轮原文、数值和证据编号，供问答及全片概述共用。"""
import re

from videomind.media import stamp
from videomind.review import check_bindings, check_durations, parse


def render_claim(data, seen, link=None, question=""):
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise ValueError("缺少来源列表")
    if not data["sources"]:
        return "当前证据不足，无法确认。"
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("缺少回答")
    out = [answer.strip()]
    for item in data["sources"]:
        if not isinstance(item, dict):
            raise ValueError("来源格式错误")
        key, quote = item.get("id"), item.get("quote", "")
        if not isinstance(key, str) or key not in seen or not isinstance(quote, str):
            raise ValueError("引用未知证据")
        source = seen[key]
        if key.startswith("F"):
            if quote:
                raise ValueError("图片引用请留空 quote")
            out.append(f"[{key}] 画面采样位置 {stamp(source)}")
        else:
            if not quote.strip() or quote not in source.text:
                raise ValueError("引文与字幕不符")
            literal = re.escape(quote.strip())
            if quote.strip()[0].isdigit():
                literal = r"(?<!\d)(?<!\d[.,])" + literal
            if quote.strip()[-1].isdigit():
                literal += r"(?!\d|[.,]\d)"
            if not re.search(literal, source.text):
                raise ValueError("引文截断了原始数字")
            out.append(f"[{key}] {stamp(source.start)}–{stamp(source.end)}  {quote}")
        if link:
            url = link(source if key.startswith("F") else source.start)
            if url:
                out[-1] += " " + url
    check_durations(data, question)
    return "\n".join(out)


def validate(data, seen, link=None, question=""):
    if "claims" not in data:
        return render_claim(data, seen, link, question), data
    claims = data["claims"]
    if not isinstance(claims, list) or not 1 <= len(claims) <= 12:
        raise ValueError("需要 1 到 12 条独立结论")
    lines = []
    sources = []
    for claim in claims:
        if not isinstance(claim, dict) or not claim.get("sources"):
            raise ValueError("每条结论都需要自己的来源")
        lines.append(render_claim(claim, seen, link, question if len(claims) == 1 else ""))
        sources.extend(claim["sources"])
    check_bindings(claims)
    return "\n".join(lines), {"claims": claims, "sources": sources}


def render(raw, seen):
    return validate(parse(raw), seen)[0]
