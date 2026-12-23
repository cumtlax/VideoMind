"""管理一次视频会话的学习状态、断点和记忆生命周期。"""

import sys
from hashlib import sha256

from videomind.memory.commands import command
from videomind.memory.history import build_history
from videomind.memory.learning import (
    Signals,
    detail,
    digest,
    progress_text,
    usable,
)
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
    def __init__(self, source, cues, session=None, *, media_id=None, temporary=None):
        self.last_evidence = ""
        self.answer_evidence = ""
        self.updates = {}
        if session is not None and (not session.strip() or len(session) > 64):
            raise ValueError("会话名需要 1 到 64 个字符")
        self.scope = (media_id or media_key(source, cues), (session or "").strip())
        self.db = MemoryStore(self.scope) if temporary is None else temporary.for_media(self.scope)
        self.owns_connection = temporary is None
        try:
            self.archive = Archive(self.db, self.scope, digest, usable, detail)
            with self.db:
                self.archive.sync()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.owns_connection:
            self.db.close()

    def checkpoint(self, job):
        return self.db.checkpoint(job)

    def store(self, job, state):
        self.db.store(job, state)

    def correction_target(self, number):
        if number is None:
            return None
        row = self.db.active_turn(number or None)
        if row and row[1] and row[2] != "已更新学习记录":
            return row
        return None

    def save(self, question, answer, job=None, *, declaration=None, expected_target=None, decision=None):
        info = declaration or (decision.signals(question) if decision else Signals())
        with self.db:
            target = self.correction_target(decision.correction if decision else None)
            if expected_target is not None and (target[0] if target else 0) != expected_target:
                raise ValueError("纠错期间会话发生变化，请用“更正 #轮次编号 说明”指定原回答。")
            # 原文供 /turn 审计。后续检索仅使用被纠正的主题和新答复，不把用户声明当作证据。
            topic = "" if declaration else None
            if not declaration and (info.preferences or info.progress or info.revoke):
                topic = question
                for item in decision.learning:
                    topic = topic.replace(item.quote, "")
                topic = topic.strip("，。 ,") or " ".join(p["topic"] for p in info.progress.values())
            if target:
                topic = "用户质疑过的主题（需重新取证）：" + target[1].removeprefix(
                    "用户质疑过的主题（需重新取证）："
                )
            turn = self.db.insert_turn(question, answer, job, importance=4 if target else decision.importance if decision else 1, topic=topic)
            if target:
                self.db.dispute(target[0], turn)
            changes = info.update(self.study())
            self.db.update_study(self.updates | changes)
            self.archive.sync()
        if target and not self.answer_evidence:
            self.last_evidence = ""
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

    def context(self, question, budget=3000, encoder=None, *, token_budget=None, decision=None):
        return build_history(self, question, budget, encoder, token_budget=token_budget, decision=decision)

    def record_declaration(self, question, decision):
        info = decision.signals(question)
        if not (info.preferences or info.progress or info.revoke):
            raise ValueError("缺少可保存的学习记录")
        self.save(question, "已更新学习记录", declaration=info)
        return self.learning()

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

    def recall(self, query, encoder, limit=3, kind="topic"):
        if encoder is not None and query:
            try:
                return recall(self.archive, query, encoder, limit, kind)
            except (RuntimeError, OSError, ValueError) as exc:
                print(f"长期记忆向量召回不可用（{type(exc).__name__}），保留关键词匹配。", file=sys.stderr)
        return recall(self.archive, query, None, limit, kind)
