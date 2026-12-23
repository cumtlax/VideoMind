"""按媒体和会话保存问答。只将有界文本摘录送入模型。"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from langchain_core.messages import AIMessage, HumanMessage

from videomind.postgres import Postgres, recall
from videomind.online import OnlineVideo
from videomind.learning import Archive, clip, excerpt, failed, for_model, history_question, progress_text, signals
from videomind.context import message_cost
from videomind.tokenization import keywords, normalize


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
        self.db = Postgres(self.scope)
        try:
            self.archive = Archive(self.db, self.scope)
            with self.db:
                self.archive.sync()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def checkpoint(self, job):
        row = self.db.execute("SELECT state FROM pending WHERE media=%s AND session=%s AND job=%s",
                              (*self.scope, job)).fetchone()
        return json.loads(row[0]) if row else None

    def store(self, job, state):
        with self.db:
            self.db.execute("INSERT INTO pending VALUES(%s,%s,%s,%s) "
                            "ON CONFLICT(media,session,job) DO UPDATE SET state=excluded.state",
                            (*self.scope, job, json.dumps(state, ensure_ascii=False)))

    def save(self, question, answer, job=None):
        with self.db:
            if job:
                self.db.execute("DELETE FROM pending WHERE media=%s AND session=%s AND job=%s",
                                (*self.scope, job))
            self.db.execute("INSERT INTO turns(media,session,question,answer) VALUES(%s,%s,%s,%s)",
                            (*self.scope, question, answer))
            changes = signals(question).update(self.study())
            self.db.executemany("INSERT INTO study VALUES(%s,%s,%s,%s) "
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
        row = self.db.execute("SELECT note FROM profiles WHERE session=%s", (self.scope[1],)).fetchone()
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
        rows = self.db.execute("SELECT field,data FROM study WHERE media=%s AND session=%s", self.scope)
        return {k: json.loads(data) for k, data in rows}

    def remember_chapter(self, chapter):
        """显式查看章节时只更新定位信息，避免把整段字幕写入问答历史。"""
        with self.db:
            self.db.execute("INSERT INTO study VALUES(%s,%s,%s,%s) "
                            "ON CONFLICT(media,session,field) DO UPDATE SET data=excluded.data",
                            (*self.scope, "chapter", json.dumps(chapter, ensure_ascii=False)))

    def note(self):
        row = self.db.execute("SELECT note FROM notes WHERE media=%s AND session=%s", self.scope).fetchone()
        return row[0] if row else ""

    def rows(self, limit):
        return self.db.execute(
            "SELECT question,answer FROM turns WHERE media=%s AND session=%s ORDER BY id DESC LIMIT %s",
            (*self.scope, limit)).fetchall()

    def recall(self, query, encoder, limit=3):
        if query and encoder is not None:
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
                self.db.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s AND turn=%s", args)
                self.db.execute("DELETE FROM extracts WHERE media=%s AND session=%s AND turn=%s", args)
                deleted = self.db.execute("DELETE FROM turns WHERE media=%s AND session=%s AND id=%s", args)
                if not deleted.rowcount:
                    return "当前会话中没有这条记录"

            self.last_evidence = self.answer_evidence = ""
            return "已删除该轮问答和检索记录，学习状态与偏好保持不变"
        if op == "/turn":
            if not re.fullmatch(r"[0-9]{1,18}", value):
                return "用法：/turn 轮次编号"
            row = self.db.execute("SELECT question,answer FROM turns WHERE media=%s AND session=%s AND id=%s",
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
                    self.db.execute("DELETE FROM profiles WHERE session=%s", (self.scope[1],))
                    return "已删除同名会话的跨视频偏好"
                self.db.execute("INSERT INTO profiles VALUES(%s,%s) "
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
                self.db.execute("INSERT INTO notes VALUES(%s,%s,%s) "
                                "ON CONFLICT(media,session) DO UPDATE SET note=excluded.note", (*self.scope, value))
            return "已更新本会话的学习备注"
        if line.strip() in ("/clear", "/forget"):
            with self.db:
                self.db.execute("DELETE FROM notes WHERE media=%s AND session=%s", self.scope)
                self.db.execute("DELETE FROM study WHERE media=%s AND session=%s AND field IN ('preferences','progress')",
                                self.scope)
                if op == "/clear":
                    self.last_evidence = ""
                    self.answer_evidence = ""
                    self.updates.clear()

                    self.archive.clear()
                    self.db.execute("DELETE FROM study WHERE media=%s AND session=%s", self.scope)
                    self.db.execute("DELETE FROM pending WHERE media=%s AND session=%s", self.scope)
                    self.db.execute("DELETE FROM turns WHERE media=%s AND session=%s", self.scope)
                    return "已清除本会话的问答、学习状态、断点和备注"
            return "已清除本视频的学习备注、自动偏好和学习进度"
        return ("可用命令：/progress 处理进度，/range 起点 终点 指定范围，/all 处理全片，"
                "/chapters 章节目录，/chapter N 单章摘要，/demo [主题] 生成演示，/state 学习状态，"
                "/evidence 查看依据，/history 近期问答，/recap [关键词] 早期摘要，/turn N 查看原问答，/forget-turn N 删除单轮，"
                "/memory /remember 内容 /forget /profile [跨视频偏好] /unprofile /clear /exit")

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
        raw = self.db.execute("""SELECT id,question,answer FROM turns WHERE media=%s AND session=%s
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
            if any(q == clip(" ".join(item[0].split()), 100) for item in rows[:2]):
                return
            if q not in included and len(included) < 3:
                if add(f"recap-{turn}", "早期问答摘录（仅作背景）" + q + " → " + a):
                    included.add(q)

        # 最近一轮保留指代。若旧问题高度匹配，先为它保留一个位置，避免被无关近邻挤掉。
        recap = []
        if budget >= 48 and len(raw) > 2:
            recap = self.recall(query, encoder)
            if recap:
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

        # 摘录不一定包含本轮关心的细节。从最近 100 条旧回答里补找匹配原句。
        if len(included) < 3 and budget >= 48 and (keys := keywords(normalize(query))):
            matches = []
            for turn, q, a in raw[2:]:
                prompt = clip(" ".join(history_question(q).split()), 100)
                if not prompt or prompt in included:
                    continue
                body = for_model(a)[:6000]
                if failed(body) or "已生成交互演示" in body:
                    continue
                score = len(keys & keywords(normalize(body)))
                if score:
                    matches.append((score, turn, prompt, body))
            for _, turn, prompt, body in sorted(matches, reverse=True):
                add_recap((turn, prompt, clip(excerpt(body, keys), 160)))
                if len(included) == 3:
                    break

        for _, group in sorted(chosen, reverse=True):
            messages.extend(group)
        return messages
