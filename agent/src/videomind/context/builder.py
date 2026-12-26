"""近期完整轮次、可追溯摘要与长期召回。视频事实须由工具另行核实。"""

import logging

from langchain_core.messages import AIMessage, HumanMessage

from videomind.context.compressor import compact
from videomind.core.context import message_cost
from videomind.rag.e5 import MODEL, encode
from videomind.rag.rerank import fuse
from videomind.rag.retrieval import Retriever
from videomind.rag.tokenization import keywords, normalize
from videomind.video.media import Cue

KEEP = 4


def pair(turn, n):
    return [
        HumanMessage(content=f"历史轮次 {turn.id} 用户提问 {turn.question}", id=f"vm-q-{n}"),
        AIMessage(content=turn.answer, id=f"vm-a-{n}"),
    ]


def recall(store, scope, turns, query):
    if not turns or not query.strip():
        return []
    index = Retriever([Cue(str(t.id), i * 5, i * 5 + 1, t.text()) for i, t in enumerate(turns)], "keyword")
    q = normalize(query)
    sparse = index.lexical(q, keywords(q), range(len(turns)))
    lexical = [turns[i].id for i in sorted(sparse, key=sparse.get, reverse=True)]
    dense = []
    try:
        # 只在查询较早历史时补向量，每轮限制冷启动开销。
        missing = [t for t in reversed(turns) if not t.indexed][:64]
        if missing:
            matrix = encode([t.text() for t in missing])
            store.vectors(scope, MODEL, [(t.id, v) for t, v in zip(missing, matrix, strict=True)])
        nearest = store.nearest(scope, MODEL, [t.id for t in turns], encode([query], query=True)[0])
        dense = [key for key, score in nearest if score >= 0.84]
    except (ValueError, RuntimeError, OSError):
        logging.getLogger(__name__).warning("记忆向量不可用，本轮仅按关键词回查")
    by_id = {t.id: t for t in turns}
    return [by_id[k] for k in fuse(lexical, dense)[:3]]


class History:
    def __init__(self, store, policy, model):
        self.store, self.policy, self.model = store, policy, model
        self.version = store.version()
        self.visible = set()
        self.auto_attempted = False
        self.before = None

    def build(self, scope, query, base=0, *, manual=False):
        scope = sorted(set(scope))
        policy = self.policy
        self.visible.clear()
        if not policy.enabled() or (manual and policy.mode == "off"):
            return [], "上下文压缩或历史注入已关闭。"
        turns = self.store.turns(scope, MODEL, before=self.before)
        recent, early = turns[-KEEP:], turns[:-KEEP]
        summary = self.store.summary(scope) if policy.mode != "off" else None
        if summary and summary[1] != [t.id for t in early[: len(summary[1])]]:
            summary = None
        consumed = len(summary[1]) if summary else 0
        note = "没有新的早期问答需要压缩。"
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
            summary, self.version, note = compact(self.store, scope, early, summary, self.model, self.version)
        if manual:
            return [], note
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
        if summary:
            add([HumanMessage(content="历史摘要（仅作背景）\n" + summary[0], id="vm-summary")])
        if early and chars > 0 and budget > 0:
            for n, t in enumerate(recall(self.store, scope, early, query)):
                add(
                    [HumanMessage(content=f"历史轮次 {t.id}（仅作背景）\n" + t.text(), id=f"vm-recap-{n}")], t
                )
        return result, note
