"""按完整问题规划学习任务和取证范围。"""

import json
import re
from dataclasses import dataclass, replace

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.context.session import VideoNotice
from videomind.core import prompts
from videomind.runtime.model import MeteredModel
from videomind.utils import parse

CLOCK = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)(?![\d:.]\d|\d)")


def question_text(question):
    """仅解析自然语言部分。URL 中的编号和问号不能被当作题号或分隔符。"""
    return re.sub(r"https?://[^\s，。！？；、]+", " ", question, flags=re.IGNORECASE).strip()


@dataclass(frozen=True)
class TurnPlan:
    mode: str = "standard"
    query: str = ""
    video: str = ""
    subject: str = ""
    compact: bool = False
    timeline: bool = False
    premise: str = ""
    basis: str = ""
    history_position: int = 0
    history_role: str = "USER"
    point: float | None = None
    show_times: bool = False
    recheck: bool = False
    inventory: bool = False
    artifacts: tuple[str, ...] = ()
    original_code: bool = False
    playback: str = "ignore"

    @property
    def route(self):
        """四条执行路径。mode 保留回答风格、取证和操作权限的差异。"""
        if self.artifacts:
            return "learning"
        if self.mode in {"history", "reasoning", "chat", "knowledge", "feedback"}:
            return "conversation"
        return "summary" if self.mode == "summary" else "video"

    @property
    def direct(self):
        return self.mode in {"advice", "opinion"}


_ORDINAL = r"(?:[1-9]\d?|[一二三四五六七八九十])"
_VIDEO_REF = re.compile(
    rf"第({_ORDINAL}(?:\s*[个段部条]?\s*(?:和|与|、|及|跟)\s*第?\s*{_ORDINAL})*\s*[个段部条]?视频)"
    rf"|视频([一二三四五六七八九十])(?!共|起|直|样|定|点|下|半|部分|分|秒|小时|[一二三四五六七八九十])"
    r"|(?:视频|\bvideos?)\s*#?([1-9]\d?(?:(?:\s*(?:和|与|、|及|and|&)\s*)[1-9]\d?)*)"
    r"(?![\d.:：分秒])", re.IGNORECASE,
)


def explicit_targets(text):
    """只解析绑定到“视频”的编号，跳过时间、章节与例题序号。"""
    ids = []
    for match in _VIDEO_REF.finditer(text):
        for number in re.findall(_ORDINAL, match[match.lastindex]):
            ids.append(int(number) if number.isdecimal() else "一二三四五六七八九十".index(number) + 1)
    return tuple(dict.fromkeys(ids))


INTENT_MODES = ["current_video", "video_list", "history", "reasoning", "operation", "choose_video", "standard", "chat",
                "feedback", "knowledge", "advice", "opinion", "fact", "visual", "summary"]
PLAN_FIELDS = {
    "playback": {"type":"string", "enum":["ignore","explain","locate"],
                 "description":"有暂停演示且问题依赖它时选 explain；明确要求跳转演示步骤时选 locate；其他情况选 ignore。"},
    "original_code": {"type":"boolean","description":"仅当用户明确要求演示沿用视频原代码时为 true。仅要视频思路、案例、语言或要求不照抄时为 false。"},
    "artifacts": {"type":"array", "items":{"type":"string", "enum":["note","visualization"]},
                  "description":"本轮需要新建的产物，可同时选两项。解释已有产物或仅询问能力填 []"},
    "point": {"type":"string","description":"原文明确指定的单个视频回放时间，如 2分10秒、01:40、3分钟。非定位、计算用量、多个时间点或范围填空字符串"},
    "timeline": {"type":"boolean","description":"仅按视频顺序梳理流程或章节时为真"},
    "inventory": {"type":"boolean","description":"只问有哪些资料通道及其覆盖情况，不涉及具体内容时为真"},
    "show_times": {"type":"boolean","description":"明确要求提供回看位置或时间标注"},
    "recheck": {"type":"boolean"},
    "history_position": {"type":"integer"},
    "history_role": {"type":"string","enum":["USER","ASSISTANT"]},
    "basis": {"type": "string", "enum": ["independent", "dialogue", "video", "detached"]},
    "case_detail": {"type":"boolean","description":"是否问当前视频具体例题或案例内部的操作、条件、原因、公式、实现或约定。独立介绍对象本身填 false"},
    "mode": {"type": "string", "enum": INTENT_MODES},
    "subject": {"type": "string", "description": "问题对象名称及类别，不含剧情或答案"},
    "premise": {"type": "string", "description": "从近期问答提取需要沿用的具体题设、条件或计量口径，不填结论"},
    "query": {"type": "string"},
    "video": {"type": "integer"},
    "reference": {"type": "string", "description": "定位非当前视频的用户原文片段，当前视频留空"},
    "compact": {"type": "boolean"},
}


INTENT_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "turn_plan", "strict": True,
    "schema": {"type": "object", "additionalProperties": False,
               "properties": PLAN_FIELDS, "required": list(PLAN_FIELDS)},
}}


@dataclass(frozen=True)
class TurnInput:
    """每轮解析一次，历史和模型不能扩展用户明确限定的范围。"""
    original: str
    text: str
    named: tuple[int, ...]
    focus: int | None
    exclusive: bool
    clocks: tuple[re.Match[str], ...]

    @classmethod
    def read(cls, question):
        text = question_text(question)
        named = explicit_targets(text)
        focus = named[0] if len(named) == 1 else None
        exclusive = focus is not None and bool(re.search(
            r"(?:只|仅)(?:看|查|按|依据|根据|针对|分析|限|限定|以)|限于|不要看其他|"
            r"\bonly\b|\bexclusively\b", text, re.IGNORECASE))
        return cls(question, text, named, focus, exclusive, tuple(CLOCK.finditer(text)))

    @property
    def clock_ms(self):
        if len(self.clocks) == 1:
            return _point(self.clocks[0][0], self.text) * 1000
        return None

    def scope(self, ctx, videos):
        if not ctx.pinned and self.focus and self.focus <= len(videos):
            return [videos[self.focus - 1].id]
        return ctx.scope()

    def bind(self, plan, ctx, videos):
        """约束普通请求与后台续答。版本变化时拒绝使用旧清单中的位置编号。"""
        if (plan.video or self.focus is not None) and (
                [(r.id,r.task_id) for r in videos] != [(r.id,r.task_id) for r in ctx.videos()]):
            raise VideoNotice("会话中的视频任务已变化，请重新提问。")
        if plan.mode == "choose_video":
            return plan
        if ctx.pinned:
            if plan.mode not in {"standard","fact","summary","visual"}:
                return TurnPlan()
            return replace(plan, video=str(ctx.current_video_id))
        if self.focus is not None and (self.exclusive or plan.route in {"video","summary","learning"}):
            if self.focus > len(videos):
                raise VideoNotice("当前会话没有这个编号的视频，请检查视频列表。")
            ctx.requested_video = videos[self.focus-1].id
            return replace(plan, video=str(ctx.requested_video))
        if plan.video and plan.route != "conversation" and plan.mode != "operation":
            try:
                ctx.requested_video = ctx.select(plan.video).id
            except ValueError as exc:
                raise VideoNotice("请从当前会话选择一个有效的视频编号。") from exc
            return replace(plan, video=str(ctx.requested_video))
        return plan


def plan_turn(model, question, messages, *, request=None, paused=None):
    """在给模型工具之前区分对话、延伸请求和取证。只接收当前上下文内的近期问答。"""
    request = request or TurnInput.read(question)
    question = request.text
    if not isinstance(model, MeteredModel) or model.remaining < 5:
        return TurnPlan()
    recent = [
        {"role": m.type, "text": m.content[:750],
         "video_evidence": m.additional_kwargs.get("grounded", False)}
        for m in messages[2:-1]
        if (m.id or "").startswith(("vm-q-", "vm-a-")) and isinstance(m.content, str)
    ][-8:]
    payload = {"videos": messages[1].content[:1200], "recent": recent, "question": question}
    if paused:
        payload["paused"] = {k: paused.get(k, 0) for k in ("method", "step")}
    focus = request.focus
    if focus is not None:
        payload["single_video"] = focus
    messages = [SystemMessage(content=prompts.PLAN_TURN), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
    try:
        reply = model.invoke(messages, stage="intent", response_format=INTENT_FORMAT)
        data = parse(reply.content, singleton=True)
    except (ValueError, OpenAIError, OSError):
        return TurnPlan()
    plan = _normalize_plan(data, question, recent, request)
    if paused and data.get("playback") in ("explain", "locate"):
        return replace(plan, playback=data["playback"])
    return plan


def _point(raw, question):
    if not isinstance(raw, str) or not raw or raw not in question:
        return None
    raw = re.sub(r"\s+", "", raw)
    clock = CLOCK.fullmatch(raw)
    if clock:
        h, m, s = clock.groups()
        return int(h or 0) * 3600 + int(m) * 60 + int(s)
    match = re.fullmatch(r"第?([0-9]{1,5})\s*(分钟?|秒)(?:([0-9]{1,2})秒)?", raw)
    if match:
        value, unit, seconds = match.groups()
        return int(value) * (1 if unit == "秒" else 60) + int(seconds or 0)
    return None


def _normalize_plan(data, question, recent, request=None):
    """只接受原文可绑定的目标，优先执行模型选定的产物和证据范围。"""
    request = request or TurnInput.read(question)

    def text(key, limit):
        value = data.get(key)
        return value.strip()[:limit] if isinstance(value, str) else ""

    if not isinstance(data, dict) or data.get("mode") not in INTENT_MODES:
        return TurnPlan()
    mode, video = data["mode"], data.get("video", 0)
    if type(video) is not int or video < 0 or not isinstance(data.get("query", ""), str):
        return TurnPlan()
    ref = text("reference", len(question))
    if len(request.named) == 1:
        video = request.named[0]
    elif not ref or ref not in question or ref == question.strip():
        video = 0
    target = str(video) if video else ""
    outputs = data.get("artifacts")
    if isinstance(outputs, list) and (goals := tuple(k for k in ("visualization", "note") if k in outputs)):
        return TurnPlan(artifacts=goals, video=target, original_code=data.get("original_code") is True)
    if mode in {"current_video", "video_list"}:
        return TurnPlan(mode)
    if mode == "summary":
        return TurnPlan(mode, video=target, compact=data.get("compact") is True, timeline=data.get("timeline") is True)
    pos = data.get("history_position")
    if mode == "history" or (mode == "chat" and pos):
        role = data.get("history_role", "USER")
        if type(pos) is not int or abs(pos) > 100000 or role not in ("USER", "ASSISTANT"):
            return TurnPlan("history")
        return TurnPlan("history", history_position=pos, history_role=role)
    point = _point(data.get("point"), question)
    if point is None and not request.clocks and mode in {"standard", "fact", "visual", "operation"}:
        offsets = re.findall(r"第\s*\d{1,5}\s*(?:分钟|分|秒)(?:\s*\d{1,2}秒)?", question)
        if len(offsets) == 1:
            point = _point(offsets[0], question)
    if mode == "operation":
        return TurnPlan(mode, point=point)

    basis = text("basis", 16)
    if basis not in ("independent", "dialogue", "video", "detached"):
        basis = ""
    recheck = data.get("recheck") is True and basis != "detached"
    if recheck and mode in {"feedback", "chat", "standard", "knowledge", "fact"}:
        mode, basis = "fact", "video"
    if data.get("case_detail") is True and basis not in {"detached", "dialogue"}:
        basis = "video"
    subject = text("subject", 160)
    premise = text("premise", 300) if recent and basis in {"video", "dialogue"} else ""
    if basis == "video" and mode in {"knowledge", "chat", "reasoning"}:
        mode = "fact"
    elif basis == "dialogue" and mode == "fact":
        mode = "reasoning"
    elif basis == "detached" and mode == "fact":
        mode = "knowledge"
    query = text("query", 160)
    if "query" not in data and (mode in {"fact", "opinion"} or (mode == "standard" and basis == "video")):
        query = question[:160]
    if mode in {"chat", "knowledge", "reasoning", "feedback"}:
        return TurnPlan(mode, subject=subject, premise=premise, basis=basis)
    if mode == "choose_video":
        return TurnPlan(mode)

    if mode == "visual" and request.clocks:
        point = request.clock_ms / 1000 if len(request.clocks) == 1 else None

    return TurnPlan(mode, query, target, subject=subject, premise=premise, basis=basis, point=point,
                    recheck=recheck, inventory=data.get("inventory") is True,
                    show_times=recheck or data.get("show_times") is True)
