"""近期完整轮次、可追溯摘要与长期召回。视频事实须由工具另行核实。"""

import logging
import re

from langchain_core.messages import AIMessage, HumanMessage

from videomind.context.compressor import compact
from videomind.context.tokens import message_cost
from videomind.rag.embedding import encode, model_id
from videomind.rag.rerank import fuse
from videomind.rag.retrieval import Retriever
from videomind.rag.tokenization import keywords, normalize
from videomind.video.media import Cue

KEEP = 4
MAX_RECALL = 3
# 百炼向量初始门槛，纯语义召回要求更高。
MIN_WITH_TERMS = 0.38
MIN_SEMANTIC = 0.60
MAX_SCORE_GAP = 0.12
# 避免疑问词本身以及它们跨词拼出的双字词成为召回依据。
QUESTION_WORDS = re.compile(
    normalize("为什么|怎么|什么|哪个|哪些|如何|多少|之前|刚才|这个|视频|请问|我们|是否|还是|关于|一下|的")
)


def topic_terms(text):
    terms = keywords(QUESTION_WORDS.sub(" ", normalize(text)))
    return {t for t in terms if len(t) > 1 or t.isascii() or len(text.strip()) == 1}


def pair(turn, n):
    return [
        HumanMessage(content=f"历史轮次 {turn.id} 用户提问 {turn.question}", id=f"vm-q-{n}"),
        AIMessage(content=turn.answer, id=f"vm-a-{n}"),
    ]


def recall(store, scope, turns, query):
    """先按相关性筛选，再融合排名。没有合适的历史时返回空列表。"""
    if not turns or not (keys := topic_terms(query)):
        return []
    index = Retriever([Cue(str(t.id), i * 5, i * 5 + 1, t.text()) for i, t in enumerate(turns)])
    sparse = index.lexical(normalize(query), keys, range(len(turns)))
    scores = {}
    indexed = set()
    try:
        # 只在查询较早历史时补向量，每轮限制冷启动开销。
        missing = [t for t in reversed(turns) if not t.indexed][:64]
        if missing:
            matrix = encode([t.text() for t in missing])
            store.vectors(scope, model_id(), [(t.id, v) for t, v in zip(missing, matrix, strict=True)])
        nearest = store.nearest(scope, model_id(), [t.id for t in turns], encode([query], query=True)[0])
        scores = dict(nearest)
        indexed = {t.id for t in turns if t.indexed}
        indexed.update(t.id for t in missing)
    except (ValueError, RuntimeError, OSError):
        logging.getLogger(__name__).warning("记忆向量不可用，本轮仅按关键词回查")
    # 纯语义命中需要更高置信度。缺向量时保留关键词通路。
    cutoff = max(scores.values(), default=0) - MAX_SCORE_GAP
    lexical = []
    for i in sorted(sparse, key=sparse.get, reverse=True):
        key = turns[i].id
        overlap = keys & index.vocab[i]
        if (
            len(overlap) >= 2
            or keys <= overlap
            or key not in indexed
            or scores.get(key, 0) >= max(MIN_WITH_TERMS, cutoff)
        ):
            lexical.append(key)
    dense = [
        key
        for key, score in scores.items()
        if score >= max(MIN_WITH_TERMS if key in lexical else MIN_SEMANTIC, cutoff)
    ]
    by_id = {t.id: t for t in turns}
    return [by_id[k] for k in fuse(lexical, dense)]


def prefer_summary(summary, candidates, query):
    """摘要和原轮次互斥。纠错或摘要遗漏了命中答案中的细节时优先回查。"""
    text, sources = summary
    ids = set(sources)
    keys = topic_terms(query)
    summary_keys = topic_terms(text)
    covered = [t for t in candidates if t.id in ids]
    if covered:
        if re.search("更正|纠正|原话|逐字|原文", query):
            return False
        missing = keys - summary_keys
        return not any(missing & topic_terms(t.answer) for t in covered)
    # 没有明确主题时仍可用摘要衔接对话。新主题不携带无关摘要。
    return not keys or bool(keys & summary_keys)


class History:
    def __init__(self, store, policy, model):
        self.store, self.policy, self.model = store, policy, model
        self.version = store.version()
        self.visible = set()
        self.visible_turns = ()
        self.previous_question = ""
        self.auto_attempted = False
        self.before = None
        self.last_comparison = None

    def comparison_hint(self, current, videos):
        """历史比较仅提供目标和检索线索，旧视频版本不能继承。"""
        self.last_comparison = None
        if not current or len(videos) < 2 or not self.policy.enabled():
            return None
        row = self.store.recent_comparison(current, self.before)
        if not row:
            return None
        turn_id, question, scope, evidence, sections = row
        targets = [n for n, v in enumerate(videos, 1) if v.id in scope]
        expected = {(str(v.id), str(v.task_id)) for v in videos if v.id in scope}
        actual = {(ref.get("video_id"), ref.get("task_id")) for ref in evidence}
        if len(targets) != len(scope) or expected != actual:
            return None
        # 旧的多题记录未必是比较，必须有明确的逐片证据编号。
        if not sections and not all(any(r.get("item") == n and r.get("video_id") == str(videos[n-1].id)
                                        for r in evidence) for n in targets):
            return None
        self.last_comparison = (turn_id, sections or {})
        return {"targets": targets, "question": question[:400]}

    def comparison_section(self, row):
        """只供消歧和核对旧说法；不可当作本轮引文。"""
        if not self.last_comparison or not self.policy.enabled():
            return ""
        section = self.last_comparison[1].get(str(row.id), {})
        if not isinstance(section, dict) or section.get("task") != str(row.task_id):
            return ""
        text = section.get("answer")
        return text[:1600] if isinstance(text, str) else ""

    def preview(self, scope):
        """规划仅需近期问答。独立问题不触发长记忆向量化或压缩。"""
        if not self.policy.enabled():
            return []
        turns = self.store.turns(sorted(set(scope)), model_id(), limit=KEEP, before=self.before)
        turns = turns[-KEEP:]
        messages = []
        for i, turn in enumerate(turns):
            question, answer = pair(turn, len(turns) - i - 1)
            # 仅供规划消歧。上一轮生成的文字不能充当本轮证据。
            messages.extend([HumanMessage(content=turn.question, id=question.id),
                             answer.model_copy(update={"additional_kwargs": {"grounded": bool(turn.evidence)}})])
        return messages

    def build(self, scope, query, base=0, *, manual=False):
        scope = sorted(set(scope))
        policy = self.policy
        self.visible.clear()
        self.visible_turns = ()
        self.previous_question = ""
        if not policy.enabled() or (manual and policy.mode == "off"):
            return [], "上下文压缩或历史注入已关闭。"
        turns = self.store.turns(scope, model_id(), before=self.before)
        recent, early = turns[-KEEP:], turns[:-KEEP]
        summary = self.store.summary(scope) if policy.mode != "off" else None
        if summary and summary[1] != [t.id for t in early[: len(summary[1])]]:
            summary = None
        consumed = len(summary[1]) if summary else 0
        memory_status = "没有新的早期问答需要压缩。"
        available = self.model.context.available
        pending = []
        if policy.mode == "auto" and not manual and len(early) > consumed:
            pending = [m for i, t in enumerate(reversed(turns[consumed:])) for m in pair(t, i)]
            if summary:
                pending.append(HumanMessage(content=summary[0]))
        if len(early) > consumed and (
            manual
            or (
                self.before is None
                and not self.auto_attempted
                and self.model.remaining > 1
                and policy.triggered(pending, base, available)
            )
        ):
            self.auto_attempted = True
            summary, self.version, memory_status = compact(
                self.store, scope, early, summary, self.model, self.version
            )
        if manual:
            return [], memory_status
        chars = policy.chars
        budget = min(policy.tokens, max(0, available - base))
        result = []

        def add(group, turn=None):
            nonlocal chars, budget
            size = sum(len(m.content) for m in group)
            cost = sum(message_cost(m) for m in group)
            if size > chars or cost > budget:
                return False
            chars -= size
            budget -= cost
            result[:0] = group
            if turn:
                self.visible.add(str(turn.id))
            return True

        for n, t in enumerate(reversed(recent)):
            if not add(pair(t, n), t):
                break
            if n == 0:
                self.previous_question = t.question[:256]
        candidates = recall(self.store, scope, early, query) if chars > 0 and budget > 0 else []
        covered = set()
        if summary and prefer_summary(summary, candidates, query):
            included = add([HumanMessage(content="历史摘要（仅作背景）\n" + summary[0], id="vm-summary")])
            covered = set(summary[1]) if included else set()
        count = 0
        seen = {normalize(t.text()) for t in recent if str(t.id) in self.visible}
        seen.update(normalize(t.text()) for t in candidates if t.id in covered)
        for turn in candidates:
            normalized = normalize(turn.text())
            if normalized in seen:
                continue
            message = HumanMessage(
                content=f"历史轮次 {turn.id}（仅作背景）\n" + turn.text(), id=f"vm-recap-{count}"
            )
            if add([message], turn):
                seen.add(normalized)
                count += 1
            if count == MAX_RECALL:
                break
        self.visible_turns = tuple(t for t in turns if str(t.id) in self.visible)
        if self.model.context.trace:
            cost = sum(message_cost(m) for m in result)
            memory_status = f"{memory_status} 历史估算 {cost} tokens，摘要覆盖 {len(covered)} 轮，回查 {count} 轮。"
        return result, memory_status
