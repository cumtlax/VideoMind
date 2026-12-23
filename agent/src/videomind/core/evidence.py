"""校验本轮原文、数值和证据编号，供问答及全片概述共用。"""

import re

from langchain_core.messages import HumanMessage, ToolMessage

from videomind.core.claims import check_bindings, check_durations
from videomind.utils.parsing import parse
from videomind.utils.text import simplified
from videomind.video.media import stamp


def wants_evidence(question):
    """提到字幕、询问含义或要求概括，不等于要求逐字展示。"""
    text = simplified(question)
    if re.search(
        r"(?:不(?:要|用|必|需要|想|显示|展示|提供|附|列|引用)|无需|别|禁止|免去|省略|隐藏|除非)[^，。！？\n]{0,16}(?:字幕|引用|引文|原文|原话|证据|依据|出处|逐字)",
        text,
    ):
        return False
    return bool(
        re.search(
            r"(?:给出|附上?|提供|列出|列举|展示|显示|查看|贴出|给我看?|发我|引用|摘录|抄出|输出|打印|要看|看看|列一下|展示一下)"
            r"(?:(?!概括|总结|解释|分析|翻译|解读|说明|理解|讲解)[^，。！？\n]){0,18}"
            r"(?:字幕(?!讲|说|什么意思|的意思|的含义)|原文|原话|引文|证据|依据|出处)|"
            r"逐字(?:引用|复述|列出|展示|抄写|稿)|(?:原话|原文|依据|出处)(?:是什么|是啥|怎么说|在哪|呢|[？?]|$)|"
            r"^(?:字幕原文|原始字幕|字幕|证据|原话)[？?。！!]*$",
            text,
        )
    )


def clean_answer(text):
    """清理模型正文里的引用标记。转写原始值仍用于逐字核验。"""
    text = re.sub(r"(?m)^\s*\[(?:S|F)\d+(?:-\d+)*\][ \t]*\d+:\d+:\d+.*$", "", text)
    text = re.sub(r"\[(?:S|F)\d+(?:-\d+)*\]", "", text)
    text = re.sub(r"https?://(?:www\.)?(?:bilibili\.com/video/|youtube\.com/watch\?|youtu\.be/)\S+", "", text)
    return simplified(text.strip())


def visible_sources(messages, seen, pictures):
    """只允许引用执行模型在本轮实际收到的字幕和图片，忽略历史与本地被裁掉的候选。"""
    lines, frames = set(), {}
    for msg in messages:
        if isinstance(msg.content, str) and (isinstance(msg, ToolMessage) or msg.id == "vm-retrieval"):
            lines.update(line for line in msg.content.splitlines() if line.startswith("["))
        if isinstance(msg, HumanMessage) and isinstance(msg.content, list) and msg.id == "vm-frames":
            for label, image in zip(msg.content[::2], msg.content[1::2]):
                if isinstance(label, dict) and isinstance(image, dict):
                    frames[label.get("text")] = image
    return {
        key: item
        for key, item in seen.items()
        if (
            frames.get(pictures[key][0]["text"]) == pictures[key][1]
            if key in pictures
            else item.render() in lines
        )
    }


def render_claim(data, seen, link=None, question="", *, citations=None):
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise ValueError("缺少来源列表")
    if not data["sources"]:
        return "当前证据不足，无法确认。"
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("缺少回答")
    out = [clean_answer(answer)]
    if not out[0]:
        raise ValueError("缺少回答正文")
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
    if citations is not None:
        citations.extend(out[1:])
        return out[0]
    return "\n".join(out)


def validate(data, seen, link=None, question="", *, citations=None):
    if "claims" not in data:
        return render_claim(data, seen, link, question, citations=citations), data
    claims = data["claims"]
    if not isinstance(claims, list) or not 1 <= len(claims) <= 12:
        raise ValueError("需要 1 到 12 条独立结论")
    lines = []
    sources = []
    for claim in claims:
        if not isinstance(claim, dict) or not claim.get("sources"):
            raise ValueError("每条结论都需要自己的来源")
        lines.append(
            render_claim(claim, seen, link, question if len(claims) == 1 else "", citations=citations)
        )
        sources.extend(claim["sources"])
    check_bindings(claims)
    return "\n".join(lines), {"claims": claims, "sources": sources}


def render(raw, seen):
    return validate(parse(raw), seen)[0]
