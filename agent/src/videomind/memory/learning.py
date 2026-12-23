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


@dataclass
class Signals:
    preferences: dict = field(default_factory=dict)
    progress: dict = field(default_factory=dict)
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


def history_question(text):
    return for_model(text)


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
