"""管理一次视频会话的学习状态、断点和记忆生命周期。"""

import sys
from hashlib import sha256

from videomind.memory.commands import command
from videomind.memory.history import build_history
from videomind.memory.learning import digest, progress_text, signals
from videomind.memory.recall import recall
from videomind.storage.archive import Archive
from videomind.storage.memory import MemoryStore
from videomind.video.online import OnlineVideo


def media_key(source, cues):
    if isinstance(source, OnlineVideo):
        digest = sha256(f"online:{source.stem}".encode())
    else:
        path = source.resolve()
        stat = path.stat()
        digest = sha256(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for c in cues:
        digest.update(f"\0{c.start}:{c.end}:{c.text}".encode())
    return digest.hexdigest()


class Memory:
    def __init__(self, source, cues, session=None, *, media_id=None):
        self.last_evidence = ""
        self.answer_evidence = ""
        self.updates = {}
        if session is not None and (not session.strip() or len(session) > 64):
            raise ValueError("会话名需要 1 到 64 个字符")
        self.scope = (media_id or media_key(source, cues), (session or "").strip())
        self.db = MemoryStore(self.scope)
        try:
            self.archive = Archive(self.db, self.scope, digest)
            with self.db:
                self.archive.sync()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def checkpoint(self, job):
        return self.db.checkpoint(job)

    def store(self, job, state):
        self.db.store(job, state)

    def save(self, question, answer, job=None):
        with self.db:
            self.db.insert_turn(question, answer, job)
            changes = signals(question).update(self.study())
            self.db.update_study(self.updates | changes)
            self.archive.sync()
        self.updates.clear()

    def forget(self, *, clear=False):
        with self.db:
            if clear:
                self.archive.clear()
            self.db.forget(clear)
        if clear:
            self.last_evidence = self.answer_evidence = ""
            self.updates.clear()

    def profile(self):
        return self.db.profile()

    def study(self):
        return self.db.study()

    def note(self):
        return self.db.note()

    def rows(self, limit):
        return self.db.rows(limit)

    def remember_chapter(self, chapter):
        with self.db:
            self.db.update_study({"chapter": chapter})

    def command(self, line, *, encoder=None):
        return command(self, line, encoder=encoder)

    def context(self, question, budget=3000, encoder=None, *, token_budget=None):
        return build_history(self, question, budget, encoder, token_budget=token_budget)

    def record_declaration(self, question):
        """纯学习声明在本地确认。包含问题的输入仍走 Agent 问答。"""
        info = signals(question)
        if info.question or not (info.preferences or info.progress):
            return None
        if any(item["status"] == "待复习" for item in info.progress.values()):
            # “我还不懂双指针”也在请求讲解，继续走问答。
            return None
        self.save(question, "已更新学习记录")
        return "已更新学习记录。\n" + self.learning()

    def learning(self):
        state = self.study()
        lines = []
        if profile := self.profile():
            lines.append("跨视频偏好　" + profile)
        if preferences := state.get("preferences"):
            lines.append("自动记录　" + "，".join(k + " " + v for k, v in preferences.items()))
        if note := self.note():
            lines.append("手动备注　" + note)
        if progress := progress_text(state):
            lines.append(progress)
        return "\n".join(lines) or "暂无学习备注"

    def recall(self, query, encoder, limit=3):
        if query and encoder is not None:
            try:
                return recall(self.archive, query, encoder, limit)
            except (RuntimeError, OSError, ValueError) as exc:
                print(f"长期记忆向量召回不可用（{type(exc).__name__}），保留关键词匹配。", file=sys.stderr)
        return self.archive.find(query, limit=limit)
