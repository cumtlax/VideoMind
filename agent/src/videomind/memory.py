"""按媒体和会话保存问答。只将有界文本摘录送入模型。"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys

from langchain_core.messages import AIMessage, HumanMessage

from videomind.retrieval import fuse
from videomind.tokenization import terms
from videomind.online import OnlineVideo


def for_model(answer):
    """保留回答正文。历史证据和本机演示路径只在本地展示。"""
    answer = re.sub(r"(?m)^\[(?:S|F)\d+(?:-\d+)?\].*$", "", answer)
    return re.sub(r"(?m)^.*[\\/]outputs[\\/]demos[\\/][^\r\n]+\.html$", "（本地演示文件）", answer).strip()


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
        self.last_evidence = ""
        self.answer_evidence = ""
        self.updates = {}
        self.vectors = {}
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
            CREATE TABLE IF NOT EXISTS study (
                media TEXT, session TEXT, field TEXT, data TEXT,
                PRIMARY KEY(media, session, field)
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
            self.db.executemany("INSERT OR REPLACE INTO study VALUES(?,?,?,?)",
                                [(*self.scope, k, json.dumps(v, ensure_ascii=False))
                                 for k, v in self.updates.items()])
        self.updates.clear()

    def study(self):
        rows = self.db.execute("SELECT field,data FROM study WHERE media=? AND session=?", self.scope)
        return {k: json.loads(data) for k, data in rows}

    def remember_chapter(self, chapter):
        """显式查看章节时只更新定位信息，避免把整段字幕写入问答历史。"""
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO study VALUES(?,?,?,?)",
                            (*self.scope, "chapter", json.dumps(chapter, ensure_ascii=False)))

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
        if op == "/evidence":
            return self.last_evidence or "当前进程还没有概述证据，请先提问“概括视频内容”。"
        if op == "/memory":
            return self.note() or "暂无学习备注"
        if op == "/state":
            state = self.study()
            lines = []
            if chapter := state.get("chapter"):
                lines.append(f"最近查看　第 {chapter['number']} 章  {chapter['title']}")
            if "summary" in state:
                lines.append("最近概括　" + state["summary"])
            if demo := state.get("demo"):
                lines.append("最近演示　" + demo["title"])
                if "values" in demo:
                    lines.append(f"数组 {demo['values']}　目标值 {demo['goal']}")
                path = Path("outputs/demos") / demo["file"]
                lines.append(str(path.resolve()) + ("" if path.is_file() else "（文件已移走）"))
            return "\n".join(lines) or "暂无学习状态"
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
                    self.last_evidence = ""
                    self.answer_evidence = ""
                    self.updates.clear()
                    self.vectors.clear()
                    self.db.execute("DELETE FROM study WHERE media=? AND session=?", self.scope)
                    self.db.execute("DELETE FROM pending WHERE media=? AND session=?", self.scope)
                    self.db.execute("DELETE FROM turns WHERE media=? AND session=?", self.scope)
                    return "已清除本会话的问答、学习状态、断点和备注"
            return "已清除学习备注"
        return "可用命令：/chapters 章节目录，/chapter N 单章摘要，/demo [主题] 生成交互演示，/state 查看学习状态，/evidence 查看最近一次概述或章节的原始依据，/history /memory /remember 内容 /forget /clear /exit"

    def semantic(self, encoder, question, older):
        """复用字幕编码器。向量只在本次会话中缓存，避免把问答写入公共字幕索引。"""
        if encoder is None or not older:
            return []
        prefix = "query: " if encoder.multilingual else "为这个句子生成表示以用于检索相关文章："
        passage = "passage: " if encoder.multilingual else ""
        texts = {i: passage + q[:160] + "\n" + a[:300] for i, q, a in older}
        missing = list(dict.fromkeys(s for s in texts.values() if s not in self.vectors))
        vectors = encoder.encode([prefix + question[:400], *missing])
        self.vectors.update(zip(missing, vectors[1:]))
        self.vectors = {s: self.vectors[s] for s in texts.values()}
        scores = {i: float(vectors[0] @ self.vectors[s]) for i, s in texts.items()}
        threshold = 0.84 if encoder.multilingual else 0.5
        return [i for i in sorted(scores, key=scores.get, reverse=True) if scores[i] >= threshold]

    def context(self, question, budget=3000, encoder=None):
        """新近问答优先，再按当前问题选取较早的相关摘录，保持原始顺序。"""
        if budget <= 0:
            return []
        rows = self.rows(102)
        note = self.note()
        messages = []
        if note:
            content = clip("学习备注（仅供理解偏好，不作视频证据）：" + note, budget)
            messages.append(HumanMessage(content=content, id="vm-note"))
            budget -= len(content)
        state = self.study()
        if chapter := state.get("chapter"):
            content = "最近查看的章节（时间单位为秒，仅供定位，回答需重新取证）" + json.dumps(chapter, ensure_ascii=False)
            if len(content) <= budget:
                messages.append(HumanMessage(content=content, id="vm-chapter"))
                budget -= len(content)
        if demo := state.get("demo"):
            fields = {k: v for k, v in demo.items() if k != "file"}
            content = "上次交付的演示（仅供追问）" + json.dumps(fields, ensure_ascii=False)
            if len(content) <= budget:
                messages.append(HumanMessage(content=content, id="vm-demo"))
                budget -= len(content)
        summary = state.get("summary")
        if summary and not any(summary in a for _, a in rows[:2]):
            content = "之前的全片概括（仅作背景）" + summary
            if len(content) <= budget:
                messages.append(HumanMessage(content=content, id="vm-summary"))
                budget -= len(content)
        keys = set(terms(question))
        rows = [(q, for_model(a)) for q, a in rows]
        older = [(i, q, a) for i, (q, a) in enumerate(rows) if i >= 2]
        scores = {i: len(keys.intersection(terms(q + " " + a[:2000]))) for i, q, a in older}
        lexical = [i for i in sorted(scores, key=scores.get, reverse=True) if scores[i]]
        try:
            semantic = self.semantic(encoder, question, older) if budget >= 100 else []
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"历史语义检索不可用（{type(exc).__name__}），保留关键词匹配。", file=sys.stderr)
            semantic = []
        candidates = list(range(min(2, len(rows)))) + fuse(lexical, semantic)
        chosen = []
        for i in candidates:
            if budget < 100 or len(chosen) >= 5:
                break
            q, a = rows[i]
            if i >= 2 and scores[i]:
                a = excerpt(a[:2000], keys)
            size = min(budget, 900 if i < 2 else 250)
            prompt = clip(q, size // 2)
            reply = clip(a or "无正文", size - len(prompt))
            chosen.append((i, prompt, reply))
            budget -= len(prompt) + len(reply)
        for i, q, a in sorted(chosen, reverse=True):
            messages.extend([HumanMessage(content=q, id=f"vm-q-{i}"), AIMessage(content=a, id=f"vm-a-{i}")])
        return messages
