"""拆分原题、限定视频、分配每题的取证预算。规划阶段不执行工具。"""

import json
import re
from dataclasses import dataclass, replace

from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError

from videomind.context.session import VideoNotice, duration_answer
from videomind.core import prompts
from videomind.core.constraints import OutputLimits, question_parts, question_text
from videomind.runtime.model import MeteredModel, invoke_at
from videomind.runtime.telemetry import report
from videomind.utils import parse

NUMBERED = re.compile(r"(?<![\w.])(\d{1,2})[.、)）](?!\d)")
# 只有明确在问画面、屏幕、外观时才允许 visual；时间段“讲了什么”等由程序降级。
VISUAL_QUESTION = re.compile(
    r"画面|屏幕|镜头|截图|图片|图里|图中|图上|画面中|帧|界面|按钮|图标|颜色|长相|外貌|穿着|表情|图表|"
    r"\b(?:screen|screenshot|image|picture|frame|appearance|look\s+like|color|button)\b",
    re.IGNORECASE,
)
# 询问当前视频、会话视频清单或解析状态时必须走工具查询，不能按闲聊用历史猜测。
VIDEO_STATE_QUESTION = re.compile(
    r"(?:当前|目前|现在|正在|选中)[^，。！？?？\n]{0,12}(?:哪个|哪一个?|哪段|什么)[^，。！？?？\n]{0,4}视频"
    r"|^(?:当前|目前|现在)的?视频(?:是|指)?(?:什么|哪个|哪个视频)?[？?]?$"
    r"|(?:有哪些|有什么|列出|列一下|查看|显示|看看)[^，。！？?？\n]{0,6}视频"
    r"|视频.{0,4}(?:列表|清单|有哪些|有几个|状态|进度)"
)


@dataclass(frozen=True)
class TurnPlan:
    mode: str = "standard"
    query: str = ""
    video: str = ""
    subject: str = ""
    compact: bool = False
    targets: tuple[int, ...] = ()
    topic: str = ""
    timeline: bool = False
    premise: str = ""
    basis: str = ""
    history_position: int = 0
    history_role: str = "USER"
    point: float | None = None
    show_times: bool = False
    recheck: bool = False
    per_video: tuple[str, ...] = ()
    dimensions: tuple[str, ...] = ()
    inventory: bool = False

    @property
    def route(self):
        """五条执行路径。mode 保留回答风格、取证和操作权限的差异。"""
        if self.mode == "visualization":
            return "visualization"
        if self.targets or self.mode in {"compare", "structure"}:
            return "compare"
        if self.mode in {"history", "reasoning", "chat"} or (self.mode == "knowledge" and not self.query):
            return "conversation"
        return "summary" if self.mode == "summary" else "video"

    @property
    def conversational(self):
        return self.mode in {"chat", "feedback"}

    @property
    def general(self):
        return self.mode in {"advice", "opinion", "knowledge"}

    @property
    def direct(self):
        return self.conversational or self.general


_ORDINAL = r"(?:[1-9]\d?|[一二三四五六七八九十])"
_VIDEO_REF = re.compile(
    rf"第({_ORDINAL}(?:\s*[个段部条]?\s*(?:和|与|、|及|跟)\s*第?\s*{_ORDINAL})*\s*[个段部条]?视频)"
    rf"|第({_ORDINAL}(?:\s*[段部]\s*(?:和|与|、|及|跟)\s*第?\s*{_ORDINAL})*)\s*[段部](?![落分])"
    rf"|视频([一二三四五六七八九十])(?!共|起|直|样|定|点|下|半|部分|分|秒|小时|[一二三四五六七八九十])"
    r"|(?:视频|\bvideos?)\s*#?([1-9]\d?(?:(?:\s*(?:和|与|、|及|and|&)\s*)[1-9]\d?)*)"
    r"(?![\d.:：分秒])", re.IGNORECASE,
)
_CN_ORDINAL = {ch: i for i, ch in enumerate("一二三四五六七八九十", 1)}


def collective_count(text, total):
    """识别“这三段视频 / 这几个视频 / 上述视频”这类整体指代，返回指代数量。"""
    match = re.search(
        r"(?:这|上述|前面?|以上)\s*([一两二三四五六七八九十\d几些]*)\s*[个段部]?\s*视频", text
    )
    if match:
        raw = match[1]
    else:
        match = re.search(r"(?:这|上述|前面?)\s*([两三])\s*[段部](?!分)", text)
        if not match:
            return None
        raw = match[1]
    if raw in ("", "几", "些"):
        return total
    if raw.isdecimal():
        return int(raw)
    if len(raw) == 1 and raw in _CN_ORDINAL:
        return _CN_ORDINAL[raw]
    return None


def explicit_targets(text):
    """只解析绑定到“视频”的编号，跳过时间、章节与例题序号。"""
    ids = []
    for match in _VIDEO_REF.finditer(text):
        for number in re.findall(_ORDINAL, match[match.lastindex]):
            ids.append(int(number) if number.isdecimal() else "一二三四五六七八九十".index(number) + 1)
    return tuple(dict.fromkeys(ids))


_CURRENT_REF = re.compile(r"(?:这[段个部条]|当前|选中[的]?)视频|本片|这段片子|\b(?:this|current|selected) video\b", re.IGNORECASE)
_OTHER_REF = re.compile(
    r"另[一外]|其他视频|其余视频|上[个部段]视频|两[段个部]视频|这[几些]个?视频|"
    r"\b(?:other|previous|both) videos?\b", re.IGNORECASE
)


def single_reference(question, named=None):
    """返回用户明确指向的单片编号，0 表示当前片，None 表示未指定或多个目标。"""
    named = explicit_targets(question) if named is None else named
    current = _CURRENT_REF.search(question)
    if len(named) > 1 or (current and named) or _OTHER_REF.search(question):
        return None
    if named:
        return named[0]
    return 0 if current else None


def duration_check(question, ctx):
    """仅匹配单一时长比较，不把播放定位、复合提问当成总时长。"""
    text = re.sub(r"\s+", "", question)
    match = re.fullmatch(
        r"(?:这[个段部条]?|当前|第[一二三四五六七八九十1-9][个段部条]?)?视频(?:比|是否比)"
        r"(\d{1,5})(分钟|秒|小时)(?:还|更)?(长|短)(?:吗|[，,]对吗)?[？?。]?"
        r"(?:请(?:给我|说明|给出)?实际时长(?:并直接判断)?[。]?)?", text)
    if not match or not ctx.current_video_id:
        return None
    target = explicit_targets(text)
    if target and target[0] > len(ctx.videos()):
        return "当前会话没有这个编号的视频，请检查视频列表。"
    row = ctx.select(str(target[0]) if target else "")
    if not row.duration_ms:
        return "视频时长尚未探测完成，暂时无法比较。"
    number, unit, direction = match.groups()
    delta = row.duration_ms - int(number) * {"小时":3600000, "分钟":60000, "秒":1000}[unit]
    actual = "长" if delta > 0 else "短" if delta < 0 else "相等"
    relation = f"比{number}{unit}{actual}" if delta else f"等于{number}{unit}"
    return f"{'是' if direction == actual else '不是'}，{duration_answer(row)}，{relation}。"


INTENT_MODES = ["history", "visualization", "reasoning", "operation", "structure", "compare", "standard", "chat", "feedback", "knowledge", "extension", "advice", "opinion", "fact", "visual", "summary"]
INTENT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "turn_plan", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "point": {"type":"string","description":"原文明确指定的单个视频回放时间，如 2分10秒、01:40、3分钟。非定位、计算用量、多个时间点或范围填空字符串"},
                "inventory": {"type":"boolean","description":"只问有哪些资料通道及其覆盖情况，不涉及具体内容时为真"},
                "show_times": {"type":"boolean","description":"明确要求提供回看位置或时间标注"},
                "recheck": {"type":"boolean"},
                "inherit_comparison": {"type":"boolean"},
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
                "topic": {"type": "string"},
                "targets": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["point","inventory","show_times","recheck","inherit_comparison","history_position", "history_role", "mode", "subject", "query", "video", "compact", "targets", "topic", "basis", "case_detail", "premise", "reference"],
        },
    },
}


def _comparison_schema():
    # 单片请求不必携带逐片拆分的输出定义。
    base = INTENT_FORMAT["json_schema"]
    schema = base["schema"]
    questions = {
        "type": "array",
        "items": {"type": "object", "additionalProperties": False,
                  "properties": {"video": {"type": "integer"}, "question": {"type": "string"}},
                  "required": ["video", "question"]},
    }
    dimensions = {"type":"array", "items":{"type":"string"},
                  "description":"用户原文中要求逐片核实的维度，按优先级排列，不含视频名或编号"}
    extended = {**schema, "properties": {**schema["properties"], "per_video": questions, "dimensions": dimensions},
                "required": [*schema["required"], "per_video", "dimensions"]}
    return {**INTENT_FORMAT, "json_schema": {**base, "schema": extended}}


COMPARISON_FORMAT = _comparison_schema()


def exact_history(question):
    """显式序号按本会话历史定位，避免模型把本轮输入当作第一轮。"""
    text = re.sub(r"\s+", "", question)
    if re.fullmatch(
        r"(?:请)?(?:复述|重复)?我(?:刚才|上次|上一轮|之前)(?:让|请)你(?:做的是什么|做什么|做了什么|干什么)"
        r"[？?，,。]?(?:只(?:复述|重复)我的(?:要求|问题|请求))?[。]?", text
    ):
        return -1
    match = re.fullmatch(
        r"(?:请|请你)?(?:告诉我|复述|重复|回顾)?(?:我(?:刚才|之前|最初)?(?:问你|问过你|问|提出)?的?)?"
        r"(第[一二三四五六七八九十]|第[1-9][0-9]{0,4}|上|上一)(?:个|次|条|轮)?(问题|提问)"
        r"(?:是什么|问了什么|说了什么)?[？?，,。]?(?:请?复述原句)?[。？?]?", text)
    if not match or not ("我" in text or "复述" in text or "问了什么" in text):
        return None
    ordinal = match[1]
    if ordinal.startswith("上"):
        return -1
    return int(ordinal[1:]) if ordinal[1:].isdigit() else "一二三四五六七八九十".index(ordinal[1:]) + 1


@dataclass(frozen=True)
class TurnInput:
    """每个根问题或子题独立解析一次；历史和模型不能扩展用户明确限定的范围。"""
    original: str
    text: str
    limits: OutputLimits
    named: tuple[int, ...]
    focus: int | None
    exclusive: bool
    clocks: tuple[re.Match[str], ...]
    prefix: str
    items: tuple[str, ...]
    checklist: tuple[str, ...]

    @classmethod
    def read(cls, question):
        text = question_text(question)
        named = explicit_targets(text)
        focus = single_reference(text, named)
        exclusive = focus is not None and bool(re.search(
            r"(?:只|仅)(?:看|查|按|依据|根据|针对|分析|限|限定|以)|限于|不要看其他|"
            r"\bonly\b|\bexclusively\b", text, re.IGNORECASE))
        prefix, parts = split_questions(text)
        return cls(question, text, OutputLimits.read(text), named, focus, exclusive,
                   tuple(CLOCK.finditer(text)), prefix, tuple(parts),
                   tuple(parts or question_parts(text)))

    def scope(self, ctx, videos):
        if not ctx.pinned and self.focus and self.focus <= len(videos):
            return [videos[self.focus - 1].id]
        return ctx.scope()

    def bind(self, plan, ctx, videos):
        """约束普通请求与后台续答。版本变化时拒绝使用旧清单中的位置编号。"""
        if (plan.per_video or plan.targets or self.focus is not None) and (
                [(r.id,r.task_id) for r in videos] != [(r.id,r.task_id) for r in ctx.videos()]):
            raise VideoNotice("会话中的视频任务已变化，请重新提问。")
        if ctx.pinned:
            if plan.mode not in {"standard","fact","summary","visual","visualization"} or plan.targets:
                return TurnPlan()
            return replace(plan, video=str(ctx.current_video_id))
        if self.focus is not None and (self.exclusive or plan.route in {"video","summary","visualization"}):
            if self.focus > len(videos) or (not self.focus and not ctx.current_video_id):
                raise VideoNotice("当前会话没有这个编号的视频，请检查视频列表。")
            ctx.requested_video = videos[self.focus-1].id if self.focus else ctx.current_video_id
            if self.exclusive and plan.route == "compare":
                plan = TurnPlan("fact", query=self.text[:160], basis="video")
            return replace(plan, video=str(ctx.requested_video))
        return plan


def plan_turn(model, question, messages, *, comparison=None, videos=(), request=None):
    """在给模型工具之前区分对话、延伸请求和取证。只接收当前上下文内的近期问答。"""
    if not isinstance(model, MeteredModel) or model.remaining < 5:
        return TurnPlan()
    request = request or TurnInput.read(question)
    question = request.text
    recent = [
        {"role": m.type, "text": m.content[:750],
         "video_evidence": m.additional_kwargs.get("grounded", False)}
        for m in messages[2:-1]
        if (m.id or "").startswith(("vm-q-", "vm-a-")) and isinstance(m.content, str)
    ][-8:]
    payload = {"videos": messages[1].content[:1200], "recent": recent, "question": question}
    focus = request.focus
    if focus is not None:
        comparison = None
        payload["single_video"] = focus or "current"
    if comparison:
        payload["comparison_history"] = comparison
    multi = len(videos) > 1
    prompt = prompts.PLAN_TURN + (prompts.INLINE_COMPARISON if multi else "")
    data = _request_plan(model, prompt, payload, "intent", COMPARISON_FORMAT if multi else INTENT_FORMAT)
    named = request.named
    if (data.get("inherit_comparison") is True and not comparison and not named
            and data.get("mode") == "compare" and not re.search(r"比较|对比|共同点|区别|几段|全部|所有|compare|versus", question, re.IGNORECASE)):
        data.update(mode="fact", basis="video", video=0, targets=[], query=question[:160],
                    premise="", topic="", subject="")
    if focus is not None and data.get("basis") != "detached":
        data.update(video=focus, targets=[], inherit_comparison=False)
        if data.get("mode") in ("compare", "structure"):
            data.update(mode="fact" if data["mode"] == "compare" else "summary", basis="video",
                        query=question[:160], premise="", topic="", subject="")
        if data.get("mode") in ("fact", "standard", "visual") and VISUAL_QUESTION.search(question):
            data.update(mode="visual", basis="video")
    attribution = bool(re.search(
        r"(?:是不是|是否|有没有)[^。！？?？]{0,16}(?:提到|说过|提过|讲到|测过|测试过|出现|包含)",
        question))
    if multi and not request.exclusive and focus is not None and focus <= len(videos) and attribution and data.get("basis") != "detached" \
            and data.get("mode") in ("fact", "standard", "visual", "compare"):
        # “第N段里是不是提到 X”需要核对其余视频才能纠正归属，不能只看第 N 段。
        data.update(mode="compare", video=0, targets=list(range(1, len(videos) + 1)),
                    inherit_comparison=False)
        focus = None
    if comparison and data.get("inherit_comparison") is True and not named and data.get("mode") in ("compare", "structure"):
        data["targets"] = comparison["targets"]
    recheck = data.get("recheck") is True and data.get("basis") != "detached"
    if recheck and data.get("mode") in ("feedback", "chat", "standard", "knowledge", "fact"):
        data.update(mode="fact", basis="video", show_times=True)
    plan = replace(_normalize_plan(data, question, recent, named), recheck=recheck)
    # 全部视频的逐片概括不应受当前选中项或不完整的模型编号列表影响。
    if multi and focus is None and not named and not re.search(r"前[一二三四五六七八九十\d]+[个部段]|其中|任选", question):
        n = collective_count(question, len(videos))
        if n == len(videos) and plan.mode in {"standard", "summary", "compare", "structure", "advice", "fact", "visual"}:
            overview = plan.mode == "summary" or (
                "分别" in question and re.search(r"概括|介绍|总结", question)
                and not re.search(r"共同|不同|对比|比较|区别|建议|选择", question))
            plan = replace(plan, mode="summary" if overview else "compare",
                           compact=plan.compact or "一句话" in question,
                           targets=tuple(range(1, n+1)))
    if not plan.targets and plan.mode in {"standard", "fact", "visual", "summary"}:
        clocks = request.clocks
        spatial = request.limits.spatial
        if spatial and not plan.targets and plan.mode != "summary":
            plan = replace(plan, mode="visual", point=None if len(clocks)>1 else plan.point)
        if len(clocks) == 2 and re.search(r"屏幕|画面|对话框|界面|按钮", question):
            plan = replace(plan, mode="visual", point=None)
        if len(clocks) == 1 and (plan.mode == "visual" or re.search(
                r"相对|摆放|落在|手里|可见|位置关系|动作|画面|屏幕", question)):
            plan = replace(plan, mode="visual", point=_point(clocks[0][0], question))
        if request.limits.periods and not clocks:
            plan = replace(plan, mode="standard", basis="video", query=plan.query or question,
                           show_times=True, point=None)
    if multi and plan.route == "compare" and plan.mode != "summary":
        dimensions = data.get("dimensions")
        if isinstance(dimensions, list):
            labels = dict.fromkeys(k.strip() for k in dimensions if isinstance(k, str)
                                   and 2 <= len(k.strip()) <= 24 and k.strip() in question)
            plan = replace(plan, dimensions=tuple(labels)[:6])
        queries = comparison_plan({"comparison": data.get("per_video")}, videos)
        if queries and set(queries) == set(plan.targets):
            plan = replace(plan, per_video=tuple(queries[n] for n in plan.targets))
    if plan.mode in ("standard", "fact", "visual") and not plan.targets:
        moment = re.search(r"(?<![0-9])([0-9]+(?:分[0-9]+)?秒)(?:左右|附近|时|处)", question)
        if moment and re.search(r"工具|动作|手里|正在做|画面|屏幕|按钮", question):
            plan = replace(plan, mode="visual", point=_point(moment[1], question))
        if request.limits.toolbar:
            plan = replace(plan, mode="visual")
    if plan.route == "video" and not plan.targets:
        offsets = re.findall(r"第\s*[0-9]{1,5}\s*(?:分钟|秒)(?:\s*[0-9]+秒)?", question)
        if len(offsets) == 1 and ("视频" in question or "画面" in question):
            plan = replace(plan, point=_point(offsets[0], question))
    return replace(plan, inventory=data.get("inventory") is True and not plan.targets)


def _request_plan(model, prompt, payload, stage="plan", schema=None):
    messages = [SystemMessage(content=prompt), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
    try:
        reply = (model.invoke(messages, stage=stage, response_format=schema)
                 if schema else invoke_at(model, stage, messages))
        return parse(reply.content, singleton=True)
    except (ValueError, OpenAIError, OSError):
        return {}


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


def _normalize_plan(data, question, recent, named=None):
    subject = data.get("subject", "")
    if not isinstance(subject, str):
        subject = ""
    mode, query, video = data.get("mode"), data.get("query", ""), data.get("video", 0)
    if (not isinstance(mode, str) or mode not in INTENT_MODES
            or not isinstance(query, str) or type(video) is not int or video < 0):
        return TurnPlan()
    basis = data.get("basis")
    if basis not in ("independent", "dialogue", "video", "detached"):
        basis = ""
    if data.get("case_detail") is True and basis not in ("detached", "dialogue"):
        basis = "video"
    premise = data.get("premise", "")
    if not isinstance(premise, str) or not recent or basis not in ("video", "dialogue"):
        premise = ""
    premise = premise.strip()[:300]
    subject = subject.strip()[:160]
    if mode == "history":
        pos, role = data.get("history_position"), data.get("history_role", "USER")
        if type(pos) is not int or abs(pos) > 100000 or role not in ("USER", "ASSISTANT"):
            return TurnPlan("history")
        return TurnPlan(mode, history_position=pos, history_role=role)
    if mode == "visualization":
        return TurnPlan(mode, subject=subject, premise=premise, basis=basis,
                        video=str(video) if video else "", query=query[:160] if basis == "video" else "")
    if mode == "reasoning" and basis == "video":
        mode = "extension"
    elif mode == "reasoning" or (basis == "dialogue" and mode in {"fact", "extension"}):
        return TurnPlan("reasoning", subject=subject, premise=premise, basis=basis)
    if basis == "detached" and mode in ("fact", "knowledge", "extension", "chat"):
        return TurnPlan("chat" if mode == "chat" else "knowledge", subject=subject, basis=basis)
    targets = data.get("targets", [])
    if isinstance(targets, list) and all(type(n) is int and n > 0 for n in targets):
        targets = tuple(dict.fromkeys(targets))
    else:
        targets = ()
    if mode == "operation":
        return TurnPlan("operation", point=_point(data.get("point"), question))
    explicit = explicit_targets(question) if named is None else named
    if len(explicit) == 1 and mode not in {"compare", "structure"}:
        targets = ()
    if len(explicit) >= 2 and (mode != "standard" or targets):
        targets = explicit
    if len(targets) >= 2:
        return TurnPlan("summary" if mode == "summary" else "compare",
                        query=query[:240], targets=targets, compact=data.get("compact") is True,
                        timeline=mode == "structure")
    if mode == "compare":
        return TurnPlan(mode, query=query)
    ordered = mode == "structure"
    if ordered:
        mode = "summary"
    if basis == "video" and mode in {"knowledge", "chat"}:
        mode = "fact"
    reference = data.get("reference")
    if mode in {"summary", "fact", "extension", "opinion", "advice", "visual", "standard"}:
        if len(explicit) == 1:
            video = explicit[0]
        elif video and (not isinstance(reference, str) or not reference.strip()
                        or reference not in question or reference.strip() == question.strip()):
            video = 0
    if mode in {"chat", "knowledge", "feedback"} and VIDEO_STATE_QUESTION.search(question.strip()):
        # 当前视频/清单/状态是事实状态，必须走工具查询，不允许模型用历史猜。
        return TurnPlan("operation")
    if mode == "visual" and not VISUAL_QUESTION.search(question) and not data.get("show_times") and not data.get("point"):
        # 时间段/概念类问题被误判为 visual 时回退到普通问答，避免无画面授权时只返回权限提示。
        mode = "standard"
    if mode in {"knowledge", "chat"}:
        return TurnPlan(mode, subject=subject, premise=premise if basis == "dialogue" else "", basis=basis or "")
    if mode == "summary":
        return TurnPlan(mode, video=str(video) if video else "", compact=data.get("compact") is True, timeline=ordered)
    if mode == "extension":
        mode = "knowledge"
        query = query.strip() or question
    if mode in {"fact", "knowledge"} and basis == "video":
        query = query.strip() or question
        if subject and subject not in query:
            query = subject[:60] + " " + query
    if mode == "standard" and basis == "video":
        query = query.strip() or question
    if mode in {"opinion", "fact"} and not query.strip():
        query = question
    topic = data.get("topic", "")
    if not isinstance(topic, str) or len(topic) > 48 or not (
        topic in question or (basis == "video" and any(topic in m["text"] for m in recent))
    ):
        topic = ""
    return TurnPlan(mode, query.strip()[:160], str(video) if video else "",
                    subject=subject, topic=topic, premise=premise, basis=basis or "",
                    point=_point(data.get("point"), question), show_times=data.get("show_times") is True)


def same_request(parts, question):
    """只执行忠于用户原文的拆分，避免计划添加额外操作。"""

    def normalize(value):
        return re.sub(r"[\s，,。；;？！?!、]+", "", value)

    return (
        isinstance(parts, list)
        and len(parts) >= 2
        and all(isinstance(x, str) and normalize(x) for x in parts)
        and len({normalize(x) for x in parts}) == len(parts)
        and normalize("".join(parts)) == normalize(question)
    )


def split_questions(text):
    """优先保留用户原有编号和公共题干，避免把小数、链接拆开。"""
    text = question_text(text)
    marks = list(NUMBERED.finditer(text))
    if len(marks) > 1 and all(int(m[1]) == i for i, m in enumerate(marks, int(marks[0][1]))):
        prefix = text[: marks[0].start()].strip()
        parts = [
            text[m.end() : marks[i + 1].start() if i + 1 < len(marks) else None].strip()
            for i, m in enumerate(marks)
        ]
        if all(parts):
            return prefix, parts
    if "://" not in text:
        parts = [p.strip() for p in re.findall(r"[^?？]+[?？]+", text) if p.strip()]
        if len(parts) > 1 and len(CLOCK.findall(text)) == 1 and CLOCK.search(parts[0]):
            # 后续问句可能共用第一句的时间坐标，交给主模型决定是否一起取帧。
            return "", []
        if len(parts) == 2:
            # 一问一追问常是同一意图，交给模型判断是否需要 tasks。
            return "", []
        if len(parts) > 1:
            tail = re.split(r"[?？]+", text)[-1].strip()
            if tail:
                parts[-1] += " " + tail
            return "", parts
    return "", []


def plan_batch(model, prefix, items, listing):
    """只让规划器标注独立性、目标和视觉需求，保留原文与原顺序。"""
    if not isinstance(model, MeteredModel) or len(items) < 3 or model.remaining <= len(items) * 3:
        return {}
    report("analyze")
    data = {"videos": listing, "prefix": prefix, "questions": items}
    result = _request_plan(model, prompts.PLAN_BATCH, data, schema={"type": "json_object"})
    rows = result.get("items")
    if not isinstance(rows, list) or len(rows) != len(items) or not all(isinstance(r, dict) for r in rows):
        return {}
    query = result.get("shared_query")
    if (isinstance(query, str) and 0 < len(query.strip()) <= 160
            and all(type(r.get("video")) is int and r["video"] == rows[0]["video"] > 0
                    and r.get("visual") is False for r in rows)):
        rows = [dict(r, shared_query=query.strip()) for r in rows]
    else:
        rows = [{k:v for k,v in r.items() if k != "shared_query"} for r in rows]
    return dict(enumerate(rows))


def comparison_plan(data, videos):
    """保留会话编号。只接受互不重复、可在本会话定位的单片事实查询。"""
    rows = data.get("comparison")
    if not isinstance(rows, list) or not 2 <= len(rows) <= min(8, len(videos)):
        return {}
    plan = {}
    for row in rows:
        if not isinstance(row, dict):
            return {}
        n, query = row.get("video"), row.get("question")
        if type(n) is not int or n in plan or not 1 <= n <= len(videos):
            return {}
        if not isinstance(query, str) or not 0 < len(query.strip()) <= 1200:
            return {}
        plan[n] = query.strip()
    return plan


def _named_targets(context, question):
    request = getattr(context, "request", None)
    if isinstance(request, TurnInput) and request.original == question:
        return request.named
    return explicit_targets(question_text(question))


def parse_plan(content, question, context):
    """普通回复没有计划。空比较字典表示目标无效，需要模型重新选择。"""
    try:
        data = parse(content)
    except ValueError:
        return [], None
    if "comparison" in data:
        targets = comparison_plan(data, context.videos())
        named = _named_targets(context, question)
        if len(named) >= 2:
            if set(named) != set(targets):
                return [], {}
            targets = {n: targets[n] for n in named}
        return list(targets.values()), targets
    items = data.get("tasks")
    return (items if same_request(items, question) else []), None


def plan_parallel_reads(model, context, calls):
    """模型直接请求多片取证时，先核对目标，再按片分配检索和核验。"""
    if not isinstance(model, MeteredModel) or model.remaining < 5:
        return {}
    summaries = len(calls) >= 2 and all(
        c["name"] == "create_output" and c["args"].get("type") == "summary" for c in calls
    )
    ids = set()
    for call in calls:
        args = call["args"]
        if call["name"] == "search_video":
            targets = args.get("video_ids") or [""]
        elif summaries or call["name"] in {"get_video_content", "get_frames"}:
            targets = [args.get("video_id", "")]
        else:
            return {}
        if not isinstance(targets, list) or not all(isinstance(t, str) for t in targets):
            return {}
        try:
            ids.update(context.select(t).id for t in targets)
        except ValueError:
            return {}
    if not 2 <= len(ids) <= 8:
        return {}
    videos = context.videos()
    targets = [n for n, v in enumerate(videos, 1) if v.id in ids]
    named = _named_targets(context, context.question)
    if len(named) >= 2 and not summaries:
        if max(named) > len(videos):
            return {}
        targets = named
    plan = plan_comparison(model, context.question, videos, targets, summaries=summaries)
    if not plan and not summaries and len(named) >= 2:
        return {n: context.question for n in targets}
    return plan


def plan_comparison(model, question, videos, targets, *, summaries=False, bound=False):
    titles = {n: videos[n-1].title for n in targets}
    prompt = prompts.PLAN_COMPARISON
    if not bound:
        prompt += '返回 {"comparison":[{"video":整数编号,"question":"独立问题"}]}。非比较问题返回 {}。'

    if summaries:
        prompt += "只有用户还要求选片推荐、比较或综合分析才拆分。只是分别概括请返回 {}。"
    payload = {"request": question, "videos": titles}
    if bound:
        fields = {str(n): {"type": "string"} for n in titles}
        schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
        prompt += "每个编号对应一个独立的事实问题，键为编号字符串，值为问题。选片时提取主题、前置知识和主要内容。只用‘本片’称呼目标，不得提其他视频。"
        data = _request_plan(model, prompt, payload, schema={"type":"json_schema","json_schema":{
            "name":"video_questions","strict":True,"schema":schema}})
        if set(data) != set(fields) or not all(isinstance(q, str) and 0 < len(q.strip()) <= 1200 for q in data.values()):
            return {}
        return {n: data[str(n)].strip() for n in titles}
    plan = comparison_plan(_request_plan(model, prompt, payload), videos)
    return {n: plan[n] for n in titles} if set(plan) == set(titles) else {}


def indexed_facts(facts):
    """按来源单独编号，补查后重新生成，不允许把别片的行号当作本片证据。"""
    return {n: {i: line for i, line in enumerate(
        dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()), 1
    )} for n, text in facts.items()}


def missing_facts(model, question, titles, facts, *, draft=None):
    """比较前检查用户要求的事实维度。每片最多补查一个缺口，不追加新主题。"""
    if isinstance(model, MeteredModel) and model.remaining < 5:
        return {}
    payload = {"request": question, "titles": titles, "verified": indexed_facts(facts)}
    propose = draft is not None and set(titles) == set(facts)
    try:
        report("verify")
        raw = invoke_at(
            model,
            "gaps",
            [
                SystemMessage(content=prompts.CHECK_GAPS + (prompts.PROPOSE_IF_COMPLETE if propose else "")),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, separators=(",",":"))),
            ],
        )
        decision = parse(raw.content)
        requests = decision.get("missing")
        if propose and requests == []:
            draft.update(analysis=decision.get("analysis"), basis=decision.get("basis"))
    except (OpenAIError, ValueError, OSError):
        return {}
    if not isinstance(requests, list) or len(requests) > len(titles):
        return {}
    result = {}
    for entry in requests:
        if isinstance(entry, dict):
            n, q = entry.get("video"), entry.get("question")
            if type(n) is int and n in titles and isinstance(q, str) and 0 < len(q.strip()) <= 500:
                result.setdefault(n, q.strip())
    return result


CLOCK = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)(?![\d:.]\d|\d)")


def initial_read(options, question, *, vision):
    """只允许规划器预取单片只读资料。时间必须与题中唯一的完整坐标一致。"""
    if options.get("independent") is not True:
        return None
    if vision and options.get("visual") is True:
        clocks = list(CLOCK.finditer(question))
        if len(clocks) == 1 and options.get("at") in (None, "", clocks[0][0]):
            hour, minute, second = clocks[0].groups()
            if hour is None or int(minute) < 60:
                t = int(hour or 0) * 3600 + int(minute) * 60 + int(second)
                return {"name": "get_frames", "args": {"timestamps": [t]}}
    query = options.get("query")
    if isinstance(query, str) and 0 < len(query.strip()) <= 160:
        return {"name": "search_video", "args": {"query": query.strip()}}
    return None


@dataclass(frozen=True)
class ItemPlan:
    number: int
    question: str
    options: dict
    frames: int

    def target(self, parent, videos):
        n = self.options.get("video")
        if type(n) is int and 1 <= n <= len(videos) and self.options.get("independent") is True:
            return parent.check_target(videos[n - 1])
        return None

    def instructions(self, parent, row, comparison, allowance):
        options = self.options
        hint = (
            parent.resume_hint
            + '\n只回答当前子问题，不再拆分。简明逐项作答，缺项说明。根据标题选片用 recommend。仅明确查询清单时返回 {"operation":"list"}。'
        )
        if row:
            hint = parent.resume_hint + f"\n限定视频 {options['video']}，本题独立取证，别讨论其他视频。"
        if comparison:
            hint += "只提取本片事实，每条按“维度：事实”写明对象、条件和单位，维度沿用提问原词。区分实测、转述与推测，专名不确定时省略。每个维度先给最关键的一条短结论，不列无关参数。若问时长，区分中途进度、完成与后续阶段，subject 用原句中该阶段的原词。"
        if options.get("visual") is True:
            hint += "\n需要视觉证据。优先指定时刻，未给时间先从相应讲解段定位画面。若标签缺失，检查更早或更晚的相关帧。遇到讲解方法切换，选择切换后稳定的画面，区分新旧标注。"
        else:
            hint += "\n优先核对字幕与已有OCR，足够时不再抽帧。口述缺少数值而测试画面可能有表格时，在本片已定位的测试段内调用 get_frames 核对，禁止凭字幕缺失断言未测。"
        hint += f"\n本题最多 {allowance} 帧。只答本题，不附带背景、其他题的答案、引文或时间数字，时间由程序添加。避免重复查证。"
        if not comparison:
            hint += "优先一两句，仅答本题，不要扩展。资料里的公式、例题或代码属于事实，用 claims。若用户要求自行推导，再使用 knowledge。"

        return hint


def prepare_items(model, parent, prefix, items, comparison):
    """原题号和原文由程序保留。无有效独立性标记时按顺序处理。"""
    marks = list(NUMBERED.finditer(parent.question))
    first = int(marks[0][1]) if not comparison and len(marks) == len(items) else 1
    plan = (
        {i: {"video": n, "independent": True, "standalone": True, "times": True}
         for i, n in enumerate(comparison)}
        if comparison
        else plan_batch(model, prefix, items, parent.listing())
    )
    if not comparison and plan:
        videos = parent.videos()
        current = next((i for i, r in enumerate(videos, 1) if r.id == parent.current_video_id), None)
        for i, options in plan.items():
            text = prefix + " " + items[i]
            named = explicit_targets(items[i]) or explicit_targets(prefix)
            reference = options.get("reference")
            if len(named) == 1:
                options["video"] = named[0]
            elif len(named) > 1:
                options["independent"] = False
            elif current and not (isinstance(reference, str) and reference.strip() and reference in text):
                options["video"] = current
    shared = plan.get(0, {}).get("shared_query")
    if (shared and not comparison and not marks and not CLOCK.search(parent.question)
            and not parent.pinned and not explicit_targets(parent.question)
            and len({p["video"] for p in plan.values()}) == 1
            and 1 <= plan[0]["video"] <= len(videos)):
        options = dict(plan[0], independent=True, query=shared, standalone=False,
                       times=any(p.get("times") is True for p in plan.values()))
        return [ItemPlan(1, parent.question, options, 0)]
    quotas = [
        min(
            parent.frames_left,
            4,
            parent.batch_frames // len(items) + int(i < parent.batch_frames % len(items)),
        )
        for i in range(len(items))
    ]
    return [
        ItemPlan(first + i, (prefix + "\n" + item).strip(), plan.get(i, {}), quotas[i])
        for i, item in enumerate(items)
    ]
