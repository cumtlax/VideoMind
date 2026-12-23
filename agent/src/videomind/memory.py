"""按媒体和会话保存问答。只将有界文本摘录送入模型。"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys

from langchain_core.messages import AIMessage, HumanMessage

from videomind.retrieval import fuse
from videomind.tokenization import keywords, normalize
from videomind.online import OnlineVideo
from videomind.learning import Archive, clip, excerpt, failed, for_model, history_question, progress_text, signals
from videomind.context import message_cost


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
    def __init__(self, source, cues, session=None, *, media_id=None, backend="sqlite", dsn=None):
        self.last_evidence = ""
        self.answer_evidence = ""
        self.updates = {}
        self.vectors = {}
        path = ":memory:"
        if backend not in ("sqlite", "postgres"):
            raise ValueError("记忆后端须为 sqlite 或 postgres")
        self.postgres = backend == "postgres"
        if self.postgres and session is None:
            raise ValueError("PostgreSQL 长期记忆需要 --session 会话名")
        if session is not None:
            if not session.strip() or len(session) > 64:
                raise ValueError("会话名需要 1 到 64 个字符")
            if not self.postgres:
                path = Path(".videomind/dialogs.sqlite3")
                path.parent.mkdir(parents=True, exist_ok=True)
        self.scope = (media_id or media_key(source, cues), (session or "").strip())
        if self.postgres:
            from videomind.postgres import Postgres
            self.db = Postgres(self.scope, dsn)
        else:
            self.db = sqlite3.connect(path)
        try:
            self._setup()
        except BaseException:
            self.close()
            raise

    def _setup(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY, media TEXT, session TEXT, question TEXT, answer TEXT
            );
            CREATE INDEX IF NOT EXISTS by_session ON turns(media, session, id);
            CREATE TABLE IF NOT EXISTS notes (
                media TEXT, session TEXT, note TEXT, PRIMARY KEY(media, session)
            );
            CREATE TABLE IF NOT EXISTS profiles (
                session TEXT PRIMARY KEY, note TEXT NOT NULL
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
        self.archive = Archive(self.db, self.scope)
        if self.postgres:
            self.db.setup_vectors()
        with self.db:
            self.archive.sync()

    def close(self):
        self.db.close()

    def checkpoint(self, job):
        row = self.db.execute("SELECT state FROM pending WHERE media=? AND session=? AND job=?",
                              (*self.scope, job)).fetchone()
        return json.loads(row[0]) if row else None

    def store(self, job, state):
        with self.db:
            self.db.execute("INSERT INTO pending VALUES(?,?,?,?) "
                            "ON CONFLICT(media,session,job) DO UPDATE SET state=excluded.state",
                            (*self.scope, job, json.dumps(state, ensure_ascii=False)))

    def save(self, question, answer, job=None):
        with self.db:
            if job:
                self.db.execute("DELETE FROM pending WHERE media=? AND session=? AND job=?",
                                (*self.scope, job))
            self.db.execute("INSERT INTO turns(media,session,question,answer) VALUES(?,?,?,?)",
                            (*self.scope, question, answer))
            changes = signals(question).update(self.study())
            self.db.executemany("INSERT INTO study VALUES(?,?,?,?) "
                                "ON CONFLICT(media,session,field) DO UPDATE SET data=excluded.data",
                                [(*self.scope, k, json.dumps(v, ensure_ascii=False))
                                 for k, v in (self.updates | changes).items()])
            self.archive.sync()
        self.updates.clear()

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

    def profile(self):
        if not self.scope[1]:
            return ""
        row = self.db.execute("SELECT note FROM profiles WHERE session=?", (self.scope[1],)).fetchone()
        return row[0] if row else ""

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

    def study(self):
        rows = self.db.execute("SELECT field,data FROM study WHERE media=? AND session=?", self.scope)
        return {k: json.loads(data) for k, data in rows}

    def remember_chapter(self, chapter):
        """显式查看章节时只更新定位信息，避免把整段字幕写入问答历史。"""
        with self.db:
            self.db.execute("INSERT INTO study VALUES(?,?,?,?) "
                            "ON CONFLICT(media,session,field) DO UPDATE SET data=excluded.data",
                            (*self.scope, "chapter", json.dumps(chapter, ensure_ascii=False)))

    def note(self):
        row = self.db.execute("SELECT note FROM notes WHERE media=? AND session=?", self.scope).fetchone()
        return row[0] if row else ""

    def rows(self, limit):
        return self.db.execute(
            "SELECT question,answer FROM turns WHERE media=? AND session=? ORDER BY id DESC LIMIT ?",
            (*self.scope, limit)).fetchall()

    def recall(self, query, encoder, limit=3):
        if self.postgres and query and encoder is not None:
            from videomind.postgres import recall
            try:
                return recall(self.archive, query, encoder, limit)
            except (RuntimeError, OSError, ValueError) as exc:
                print(f"长期记忆向量召回不可用（{type(exc).__name__}），保留关键词匹配。", file=sys.stderr)
        return self.archive.find(query, limit=limit)

    def command(self, line, *, encoder=None):
        op, _, value = line.strip().partition(" ")
        value = value.strip()
        if op == "/history":
            return "\n\n".join(f"问：{q}\n答：{a}" for q, a in reversed(self.rows(10))) or "暂无历史问答"
        if op == "/recap":
            hits = self.recall(value, encoder, limit=6)
            ordered = hits if value else reversed(hits)
            return "\n".join(f"#{i}  {q} → {a}" for i, q, a in ordered) or "暂无匹配的早期摘要，最近两轮可用 /history 查看。"
        if op == "/forget-turn":
            if not re.fullmatch(r"[0-9]{1,18}", value):
                return "用法：/forget-turn 轮次编号"
            args = (*self.scope, int(value))
            with self.db:
                self.db.execute("DELETE FROM extract_terms WHERE media=? AND session=? AND turn=?", args)
                self.db.execute("DELETE FROM extracts WHERE media=? AND session=? AND turn=?", args)
                deleted = self.db.execute("DELETE FROM turns WHERE media=? AND session=? AND id=?", args)
                if not deleted.rowcount:
                    return "当前会话中没有这条记录"
            self.vectors.clear()
            self.last_evidence = self.answer_evidence = ""
            return "已删除该轮问答和检索记录，学习状态与偏好保持不变"
        if op == "/turn":
            if not re.fullmatch(r"[0-9]{1,18}", value):
                return "用法：/turn 轮次编号"
            row = self.db.execute("SELECT question,answer FROM turns WHERE media=? AND session=? AND id=?",
                                  (*self.scope, int(value))).fetchone()
            return f"问：{row[0]}\n答：{row[1]}" if row else "当前会话中没有这条记录"
        if op in ("/profile", "/unprofile"):
            if not self.scope[1]:
                return "请用 --session 指定会话名，相同会话名可共用跨视频偏好。"
            if op == "/profile" and not value:
                return self.profile() or "暂无跨视频偏好"
            if len(value) > 400:
                return "跨视频偏好最多 400 字"
            with self.db:
                if op == "/unprofile":
                    self.db.execute("DELETE FROM profiles WHERE session=?", (self.scope[1],))
                    return "已删除同名会话的跨视频偏好"
                self.db.execute("INSERT INTO profiles VALUES(?,?) "
                                "ON CONFLICT(session) DO UPDATE SET note=excluded.note", (self.scope[1], value))
            return "已更新同名会话的跨视频偏好"
        if op == "/evidence":
            return self.last_evidence or "当前进程还没有概述证据，请先提问“概括视频内容”。"
        if op == "/memory":
            return self.learning()
        if op == "/state":
            state = self.study()
            lines = []
            if progress := progress_text(state):
                lines.append(progress)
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
                self.db.execute("INSERT INTO notes VALUES(?,?,?) "
                                "ON CONFLICT(media,session) DO UPDATE SET note=excluded.note", (*self.scope, value))
            return "已更新本会话的学习备注"
        if line.strip() in ("/clear", "/forget"):
            with self.db:
                self.db.execute("DELETE FROM notes WHERE media=? AND session=?", self.scope)
                self.db.execute("DELETE FROM study WHERE media=? AND session=? AND field IN ('preferences','progress')",
                                self.scope)
                if op == "/clear":
                    self.last_evidence = ""
                    self.answer_evidence = ""
                    self.updates.clear()
                    self.vectors.clear()
                    self.archive.clear()
                    self.db.execute("DELETE FROM study WHERE media=? AND session=?", self.scope)
                    self.db.execute("DELETE FROM pending WHERE media=? AND session=?", self.scope)
                    self.db.execute("DELETE FROM turns WHERE media=? AND session=?", self.scope)
                    return "已清除本会话的问答、学习状态、断点和备注"
            return "已清除本视频的学习备注、自动偏好和学习进度"
        return ("可用命令：/progress 处理进度，/range 起点 终点 指定范围，/all 处理全片，"
                "/chapters 章节目录，/chapter N 单章摘要，/demo [主题] 生成演示，/state 学习状态，"
                "/evidence 查看依据，/history 近期问答，/recap [关键词] 早期摘要，/turn N 查看原问答，/forget-turn N 删除单轮，"
                "/memory /remember 内容 /forget /profile [跨视频偏好] /unprofile /clear /exit")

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

    def context(self, question, budget=3000, encoder=None, *, token_budget=None):
        """先为追问保留最近对话和定位状态，再召回旧摘录。字符和 token 两项上限同时生效。"""
        if budget <= 0 or (token_budget is not None and token_budget <= 0):
            return []
        messages, chosen = [], []
        remaining = token_budget
        state = self.study()
        current = signals(question)
        state.update(current.update(state))
        query = current.question or question
        keys = keywords(normalize(query))
        raw = self.db.execute("""SELECT id,question,answer FROM turns WHERE media=? AND session=?
                               ORDER BY id DESC LIMIT 102""", self.scope).fetchall()
        rows = []
        for _, q, a in raw:
            cleaned = history_question(q)
            body = for_model(a)
            if cleaned and not failed(body):
                rows.append((cleaned, body))

        def reserve(group):
            nonlocal budget, remaining
            length = sum(len(m.content) for m in group)
            if length > budget:
                return False
            if remaining is not None:
                cost = sum(message_cost(m) for m in group)
                if cost > remaining:
                    return False
                remaining -= cost
            budget -= length
            return True

        def add(name, text):
            msg = HumanMessage(content=text, id="vm-" + name)
            if reserve([msg]):
                messages.append(msg)
                return True
            return False

        def pair(i, size):
            q, a = rows[i]
            if i >= 2:
                a = excerpt(a[:2000], keys)
            size = min(budget, size)
            while size >= 48:
                prompt = clip(q, size // 2)
                reply = clip(a or "无正文", size - len(prompt))
                group = [HumanMessage(content=prompt, id=f"vm-q-{i}"), AIMessage(content=reply, id=f"vm-a-{i}")]
                if reserve(group):
                    chosen.append((i, group))
                    return
                size //= 2

        # 指代上一章或上次演示时，结构化状态不截断，避免半个数组被当成完整输入。
        fields = []
        if chapter := state.get("chapter"):
            fields.append(("chapter", "最近查看的章节（秒，仅供定位）" + json.dumps(chapter, ensure_ascii=False)))
        if demo := state.get("demo"):
            values = {k: v for k, v in demo.items() if k != "file"}
            fields.append(("demo", "上次交付的演示（仅供追问）" + json.dumps(values, ensure_ascii=False)))
        focus = ("demo" if re.search(r"演示|数组|目标|指针|demo", query, re.I) else
                 "chapter" if re.search(r"章|上节|这一节|chapter", query, re.I) else "")
        for name, content in fields:
            if name == focus:
                add(name, content)
        if note := self.note():
            add("note", "手动学习备注（仅供理解偏好）：" + note)
        if preferences := state.get("preferences"):
            add("preferences", "用户明确的表达偏好：" + json.dumps(preferences, ensure_ascii=False))
        if rows:
            pair(0, min(900, max(100, budget // 2)))
        if profile := self.profile():
            add("profile", "通用学习偏好：" + profile)
        for name, content in fields:
            if name != focus:
                add(name, content)
        if progress := progress_text(state):
            add("progress", "学习进度（用户自述）：" + clip(progress, 240))
        included = set()

        def add_recap(row):
            turn, q, a = row
            if self.postgres and any(q == clip(" ".join(item[0].split()), 100) for item in rows[:2]):
                return
            if q not in included and len(included) < 3:
                if add(f"recap-{turn}", "早期问答摘录（仅作背景）" + q + " → " + a):
                    included.add(q)

        # 最近一轮保留指代。若旧问题高度匹配，先为它保留一个位置，避免被无关近邻挤掉。
        recap = []
        if self.postgres and budget >= 48 and len(raw) > 2:
            recap = self.recall(query, encoder)
            if recap:
                add_recap(recap[0])
        elif len(raw) == 102 and keys and budget >= 48:
            recap = self.archive.find(query, limit=2, before=raw[-1][0])
            if recap:
                matched = keys & keywords(normalize(recap[0][1]))
                if len(matched) >= max(2, len(keys) * 0.6):
                    add_recap(recap[0])
        if len(rows) > 1:
            pair(1, min(900, max(100, budget // 2)))
        summary = state.get("summary")
        if summary and not any(summary in a for _, a in rows[:2]):
            add("summary", "之前的全片概括（仅作背景）" + summary)

        # 已归档的早期内容可跨越最近 102 轮。继续学习时，额外提供去重的近期主题回顾。
        if len(raw) >= 8 and re.search(r"继续|接着|复习|学过|回顾|上次|之前", query):
            recap += self.archive.find(limit=6)
        for row in recap:
            add_recap(row)

        if not self.postgres and len(included) < 3 and budget >= 48 and (remaining is None or remaining >= 24):
            older = [(i, q, a) for i, (q, a) in enumerate(rows) if i >= 2 and clip(q, 100) not in included]
            scores = {i: len(keys & keywords(normalize(q + " " + a[:2000]))) for i, q, a in older}
            lexical = [i for i in sorted(scores, key=scores.get, reverse=True) if scores[i]]
            try:
                semantic = self.semantic(encoder, query, older)
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"历史语义检索不可用（{type(exc).__name__}），保留关键词匹配。", file=sys.stderr)
                semantic = []
            for i in fuse(lexical, semantic)[:max(0, 3-len(included))]:
                pair(i, 250)
        for _, group in sorted(chosen, reverse=True):
            messages.extend(group)
        return messages
