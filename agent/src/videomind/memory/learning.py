"""从用户明确的自述更新学习记录。在本地整理早期问答，不请求聊天服务。"""

import re
from dataclasses import dataclass, field

from videomind.rag.tokenization import keywords, normalize


def clip(text, size):
    if size <= 0:
        return ""
    return text if len(text) <= size else text[: size - 1] + "…"


def for_model(answer):
    """旧证据、文件路径和网页回看地址留在原始历史里。"""
    answer = re.sub(r"(?m)^\[(?:S|F)\d+(?:-\d+)?\].*$", "", answer)
    answer = re.sub(r"(?m)^.*[\\/]outputs[\\/]demos[\\/][^\r\n]+\.html$", "（本地演示文件）", answer)
    return re.sub(r"https?://\S+|\[(?:S|F|R)\d+(?:-\d+)*\]", "", answer).strip()


def excerpt(answer, keys):
    sentences = re.split(r"(?<=[。！？!?])\s*|(?<=\.)\s+|\n+", answer)
    return max(sentences, key=lambda s: len(keys & keywords(normalize(s))))


LANGUAGES = {
    "java": "Java",
    "python": "Python",
    "c++": "C++",
    "javascript": "JavaScript",
    "go": "Go",
    "rust": "Rust",
    "typescript": "TypeScript",
    "c#": "C#",
    "sql": "SQL",
}
PREFIX = r"(?:我)?(?:希望|喜欢|偏好|习惯)?(?:你)?(?:以后|今后|后续|之后|默认|接下来)?(?:都|一直)?(?:请)?"
EXAMPLE = re.compile(
    PREFIX + r"(?:改用|改成用|用|使用|拿|换成|换用)\s*"
    r"(JavaScript|TypeScript|Python|Java|C\+\+|C#|Go|Rust|SQL)\s*"
    r"(?:来|给我)?(?:举例|写示例|写代码|讲解|解释|作为示例)(?:子|说明)?",
    re.I,
)
STYLE = re.compile(
    PREFIX + r"(?:用)?(简短|简洁|简要|详细|通俗|简体中文|英文|中文)"
    r"(?:一点|一些|地|的方式|的)?(?:回答|解释|讲解|说明|回复)(?:问题)?"
)
STYLE_AFTER = re.compile(
    PREFIX + r"(?:回答|解释|讲解|说明|回复)(?:时)?(?:请)?(简短|简洁|简要|详细|通俗)(?:一点|一些)?"
)
PROGRESS = re.compile(
    r"我(?:现在|已经|还是|仍然|还|已)?(没(?:有)?理解|不理解|没搞懂|不懂|没弄懂|没看懂|没懂|掌握了?|理解了|弄懂了|学会了|熟悉)"
    r"\s*([\w +#.-]{1,36})"
)


@dataclass
class Signals:
    preferences: dict = field(default_factory=dict)
    progress: dict = field(default_factory=dict)
    question: str = ""
    revoke: str = ""

    def update(self, state):
        changes = {}
        if self.preferences or self.revoke:
            prefs = {**state.get("preferences", {}), **self.preferences}
            if self.revoke and prefs.get("示例语言") == self.revoke:
                prefs.pop("示例语言")
            changes["preferences"] = prefs
        if self.progress:
            items = dict(state.get("progress", {}))
            for key, value in self.progress.items():
                items.pop(key, None)
                items[key] = value
            changes["progress"] = items
        return changes


PREFERRED = re.compile(
    r"我(?:平时|一直|通常)?(?:更|比较)?(?:习惯|喜欢|偏好|爱用|倾向于)(?:用|看|拿)?\s*"
    r"(JavaScript|TypeScript|Python|Java|C\+\+|C#|Go|Rust|SQL)\s*(?:的)?(?:例子|案例|示例|代码|举例|讲解)",
    re.I,
)
REVOKE = re.compile(
    r"(?:以后|今后|后续|默认|我)?(?:请)?(?:不要再|不要|不再|别再|别|不用再|不想再)(?:用|使用|拿|看)?\s*"
    r"(JavaScript|TypeScript|Python|Java|C\+\+|C#|Go|Rust|SQL)\s*(?:的)?(?:举例|示例|例子|讲解|写代码)了?",
    re.I,
)
INVERTED = re.compile(
    r"([\w +#.-]{1,36}?)我(?:现在|已经|还是|仍然|还|已)?(弄懂了|懂了|搞懂了|理解了|掌握了|学会了|没懂|没看懂|没搞懂|不懂|不理解)"
)


def signals(text):
    """仅接受完整、无歧义的声明子句。保留其余问句，便于遗忘旧偏好。"""
    result = Signals()
    remaining = []
    for part in re.findall(r"[^，,。；;！!？?\n]+[，,。；;！!？?\n]?", text):
        clause = part.strip().rstrip("，,。；;！!").strip()
        example = EXAMPLE.fullmatch(clause) or PREFERRED.fullmatch(clause)
        style = STYLE.fullmatch(clause) or STYLE_AFTER.fullmatch(clause)
        progress = PROGRESS.fullmatch(clause)
        inverted = INVERTED.fullmatch(clause)
        if inverted and not re.search("这个|那个|刚才|老师|为什么|什么|如果|不对|怎么", inverted[1]):
            topic = inverted[1].strip()
            if re.search(r"\w", topic):
                status = "待复习" if inverted[2].startswith(("没", "不")) else "已掌握"
                result.progress[normalize(topic)] = {"topic": topic, "status": status}
                continue
        if revoked := REVOKE.fullmatch(clause):
            result.revoke = LANGUAGES[revoked[1].lower()]
        elif example and re.search(
            "以后|今后|后续|默认|喜欢|希望|偏好|习惯|改用|换用|换成|爱用|倾向于", clause
        ):
            result.revoke = ""
            result.preferences["示例语言"] = LANGUAGES[example[1].lower()]
        elif style and re.search("以后|今后|后续|默认|喜欢|希望|偏好|习惯", clause):
            key = "回复语言" if style[1] in ("简体中文", "中文", "英文") else "讲解方式"
            result.preferences[key] = style[1]
        elif (
            progress
            and re.search(r"\w", progress[2])
            and not re.search(
                r"为什么|怎么|什么|是否|[吗呢么]|这个|那个|这一|刚才|请|但是|还是|不对|错了", progress[2]
            )
        ):
            topic = progress[2].strip()
            status = (
                "待复习"
                if progress[1].startswith(("没", "不"))
                else "熟悉"
                if progress[1] == "熟悉"
                else "已掌握"
            )
            result.progress[normalize(topic)] = {"topic": topic, "status": status}
        else:
            remaining.append(part)
    result.question = (
        "".join(remaining).strip("，,。；;！! \n")
        if result.preferences or result.progress or result.revoke
        else text
    )
    return result


def history_question(text):
    info = signals(text)
    # 保留“我不懂 X”对应的实际讲解，后续掌握 X 时不再复述旧的困难标签。
    topics = [item["topic"] for item in info.progress.values() if item["status"] == "待复习"]
    return for_model(" ".join([*topics, info.question]).strip())


def progress_text(state, query=""):
    topics = list(state.get("progress", {}).values())
    if query:
        keys = keywords(normalize(query))
        topics.sort(key=lambda t: len(keys & keywords(normalize(t["topic"]))))
    return "；".join(
        status + " " + "、".join(items)
        for status in ("待复习", "已掌握", "熟悉")
        if (items := [item["topic"] for item in reversed(topics) if item["status"] == status])
    )


def usable(answer):
    """局部失败只过滤不确定句；清除引文、路径和演示产物。"""
    text = for_model(answer)
    if "已生成交互演示" in text:
        return ""
    if not failed(text):
        return text
    return "\n".join(
        s.strip()
        for s in re.split(r"(?<=[。！？!?])|\n", text)
        if s.strip() and not failed(s) and s.strip() not in ("但是", "但", "不过")
    )


def detail(text, keys, size=180):
    """先定位关键词密集的原句，超长句按命中位置开窗。"""
    if not text or not keys:
        return clip(text, size)
    sentence = excerpt(text, keys)
    if len(sentence) <= size:
        return sentence

    def coverage(span):
        return len(keys & keywords(normalize(span)))

    windows = (sentence[i : i + size] for i in range(0, len(sentence), max(1, size // 2)))
    return max(windows, key=coverage)


def failed(answer):
    return bool(re.search(r"证据不足|未完成|达到调用上限|无法确认|请提供视频并开启", answer))


def digest(question, answer):
    """每轮提取一句与提问最相关的回答，并保留与原始轮次的对应关系。"""
    q = history_question(question)
    a = usable(answer)
    if not q or not a:
        return None
    keys = keywords(normalize(q))
    sentence = excerpt(a[:6000], keys)
    if not sentence.strip():
        return None
    return clip(" ".join(q.split()), 100), clip(" ".join(sentence.split()), 160)


def semantic_style(text, encoder):
    """只对明确的单句学习偏好做本地语义分类，不接受自由生成的用户属性。"""
    if encoder is None or encoder.multilingual or not 6 <= len(text) <= 64:
        return None
    if not re.match(r"^我(?:平时|通常|一直)?(?:更|比较)?(?:喜欢|希望|偏好|习惯)", text):
        return None
    if re.search(r"这次|暂时|不|别|没|不要|如果|老师|他说|[?？吗呢，,；;\n]", text):
        return None
    if not re.search(r"答|解释|讲|说|说明|回复", text):
        return None
    labels = ("简洁", "详细", "通俗")
    prototypes = [
        "我喜欢简短的回答",
        "我偏好开门见山的答复",
        "我希望只讲要点",
        "我希望回答展开讲解每一步",
        "我喜欢逐步详细解释",
        "我喜欢把每一步都讲透",
        "我希望用通俗易懂的语言解释",
        "我喜欢简单易懂的大白话",
        "我喜欢浅显易懂的讲解",
    ]
    try:
        matrix = encoder.encode([text, *prototypes])
        scores = (matrix[1:] @ matrix[0]).reshape(3, 3).max(axis=1)
        best = int(scores.argmax())
        if scores[best] >= 0.78 and scores[best] - sorted(scores)[-2] >= 0.05:
            return Signals(preferences={"讲解方式": labels[best]})
    except (ValueError, RuntimeError, OSError):
        pass
    return None
