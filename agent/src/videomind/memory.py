"""按媒体和会话保存问答。只将有界文本摘录送入模型。"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage

from videomind.retrieval import terms
from videomind.online import OnlineVideo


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


def clip(text, size):
    return text if len(text) <= size else text[:size-1] + "…"


def excerpt(answer, keys):
    sentences = re.split(r"(?<=[。！？.!?])\s*|\n+", answer)
    return max(sentences, key=lambda s: len(keys.intersection(terms(s))))


class Memory:
    def __init__(self, source, cues, session=None):
        path = ":memory:"
        if session is not None:
            if not session.strip() or len(session) > 64:
                raise ValueError("会话名需要 1 到 64 个字符")
            path = Path(".videomind/dialogs.sqlite3")
            path.parent.mkdir(parents=True, exist_ok=True)
        self.scope = (media_key(source, cues), (session or "").strip())
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY, media TEXT, session TEXT, question TEXT, answer TEXT
            );
            CREATE INDEX IF NOT EXISTS by_session ON turns(media, session, id);
            CREATE TABLE IF NOT EXISTS notes (
                media TEXT, session TEXT, note TEXT, PRIMARY KEY(media, session)
            );
            CREATE TABLE IF NOT EXISTS pending (
                media TEXT, session TEXT, job TEXT, state TEXT,
                PRIMARY KEY(media,session,job)
            );
        """)

    def close(self):
        self.db.close()

    def checkpoint(self, job):
        row = self.db.execute("SELECT state FROM pending WHERE media=? AND session=? AND job=?",
                              (*self.scope, job)).fetchone()
        return json.loads(row[0]) if row else None

    def store(self, job, state):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO pending VALUES(?,?,?,?)",
                            (*self.scope, job, json.dumps(state, ensure_ascii=False)))

    def save(self, question, answer, job=None):
        with self.db:
            if job:
                self.db.execute("DELETE FROM pending WHERE media=? AND session=? AND job=?",
                                (*self.scope, job))
            self.db.execute("INSERT INTO turns(media,session,question,answer) VALUES(?,?,?,?)",
                            (*self.scope, question, answer))

    def note(self):
        row = self.db.execute("SELECT note FROM notes WHERE media=? AND session=?", self.scope).fetchone()
        return row[0] if row else ""

    def rows(self, limit):
        return self.db.execute(
            "SELECT question,answer FROM turns WHERE media=? AND session=? ORDER BY id DESC LIMIT ?",
            (*self.scope, limit)).fetchall()

    def command(self, line):
        op, _, value = line.strip().partition(" ")
        value = value.strip()
        if op == "/history":
            return "\n\n".join(f"问：{q}\n答：{a}" for q, a in reversed(self.rows(10))) or "暂无历史问答"
        if op == "/memory":
            return self.note() or "暂无学习备注"
        if op == "/remember":
            if not 1 <= len(value) <= 400:
                return "用法：/remember 学习备注（最多 400 字，覆盖原备注）"
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO notes VALUES(?,?,?)", (*self.scope, value))
            return "已更新本会话的学习备注"
        if line.strip() in ("/clear", "/forget"):
            with self.db:
                self.db.execute("DELETE FROM notes WHERE media=? AND session=?", self.scope)
                if op == "/clear":
                    self.db.execute("DELETE FROM pending WHERE media=? AND session=?", self.scope)
                    self.db.execute("DELETE FROM turns WHERE media=? AND session=?", self.scope)
                    return "已清除本会话的问答和备注"
            return "已清除学习备注"
        return "可用命令：/history /memory /remember 内容 /forget /clear /exit"

    def context(self, question, budget=3000):
        """新近问答优先，再按当前问题选取较早的相关摘录，保持原始顺序。"""
        if budget <= 0:
            return []
        rows = self.rows(102)
        note = self.note()
        messages = []
        if note:
            content = clip("学习备注（仅供理解偏好，不作视频证据）：" + note, budget)
            messages.append(HumanMessage(content=content))
            budget -= len(content)
        keys = set(terms(question))
        candidates = []
        for i, (q, a) in enumerate(rows):
            # 展示时由 render 追加的原文、来源编号不进入新一轮上下文。
            a = re.sub(r"(?m)^\[(?:S|F)\d+(?:-\d+)?\].*$", "", a).strip()
            if i >= 2:
                a = excerpt(a[:2000], keys)
            score = len(keys.intersection(terms(q + " " + a)))
            if i < 2 or score:
                candidates.append((i, score, q, a))
        chosen = []

        def priority(row):
            i, score, _, _ = row
            return (0, i) if i < 2 else (1, -score)

        for i, _, q, a in sorted(candidates, key=priority):
            if budget < 100 or len(chosen) >= 5:
                break
            size = min(budget, 900 if i < 2 else 250)
            prompt = clip(q, size // 2)
            reply = clip(a or "无正文", size - len(prompt))
            chosen.append((i, prompt, reply))
            budget -= len(prompt) + len(reply)
        for _, q, a in sorted(chosen, reverse=True):
            messages.extend([HumanMessage(content=q), AIMessage(content=a)])
        return messages
