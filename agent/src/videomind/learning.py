"""从用户明确的自述更新学习记录。在本地整理早期问答，不请求聊天服务。"""
from dataclasses import dataclass, field
import re

from videomind.tokenization import keywords, normalize


def clip(text, size):
    if size <= 0:
        return ""
    return text if len(text) <= size else text[:size-1] + "…"


def for_model(answer):
    """旧证据、文件路径和网页回看地址留在原始历史里。"""
    answer = re.sub(r"(?m)^\[(?:S|F)\d+(?:-\d+)?\].*$", "", answer)
    answer = re.sub(r"(?m)^.*[\\/]outputs[\\/]demos[\\/][^\r\n]+\.html$", "（本地演示文件）", answer)
    return re.sub(r"https?://\S+|\[(?:S|F|R)\d+(?:-\d+)*\]", "", answer).strip()


def excerpt(answer, keys):
    sentences = re.split(r"(?<=[。！？!?])\s*|(?<=\.)\s+|\n+", answer)
    return max(sentences, key=lambda s: len(keys & keywords(normalize(s))))


LANGUAGES = {"java": "Java", "python": "Python", "c++": "C++", "javascript": "JavaScript",
             "go": "Go", "rust": "Rust", "typescript": "TypeScript", "c#": "C#", "sql": "SQL"}
PREFIX = r"(?:我)?(?:希望|喜欢|偏好|习惯)?(?:你)?(?:以后|今后|后续|之后|默认|接下来)?(?:都|一直)?(?:请)?"
EXAMPLE = re.compile(PREFIX + r"(?:改用|改成用|用|使用|拿|换成|换用)\s*"
                     r"(JavaScript|TypeScript|Python|Java|C\+\+|C#|Go|Rust|SQL)\s*"
                     r"(?:来|给我)?(?:举例|写示例|写代码|讲解|解释|作为示例)(?:子|说明)?", re.I)
STYLE = re.compile(PREFIX + r"(?:用)?(简短|简洁|简要|详细|通俗|简体中文|英文|中文)"
                   r"(?:一点|一些|地|的方式|的)?(?:回答|解释|讲解|说明|回复)(?:问题)?")
STYLE_AFTER = re.compile(PREFIX + r"(?:回答|解释|讲解|说明|回复)(?:时)?(?:请)?(简短|简洁|简要|详细|通俗)(?:一点|一些)?")
PROGRESS = re.compile(r"我(?:现在|已经|还是|仍然|还|已)?(没(?:有)?理解|不理解|没搞懂|不懂|没弄懂|没看懂|没懂|掌握了?|理解了|弄懂了|学会了|熟悉)"
                      r"\s*([\w +#.-]{1,36})")


@dataclass
class Signals:
    preferences: dict = field(default_factory=dict)
    progress: dict = field(default_factory=dict)
    question: str = ""

    def update(self, state):
        changes = {}
        if self.preferences:
            changes["preferences"] = {**state.get("preferences", {}), **self.preferences}
        if self.progress:
            items = dict(state.get("progress", {}))
            for key, value in self.progress.items():
                items.pop(key, None)
                items[key] = value
            changes["progress"] = dict(list(items.items())[-20:])
        return changes


def signals(text):
    """仅接受完整、无歧义的声明子句。保留其余问句，便于遗忘旧偏好。"""
    result = Signals()
    remaining = []
    for part in re.findall(r"[^，,。；;！!？?\n]+[，,。；;！!？?\n]?", text):
        clause = part.strip().rstrip("，,。；;！!").strip()
        example = EXAMPLE.fullmatch(clause)
        style = STYLE.fullmatch(clause) or STYLE_AFTER.fullmatch(clause)
        progress = PROGRESS.fullmatch(clause)
        if example and re.search("以后|今后|后续|默认|喜欢|希望|偏好|习惯|改用|换用|换成", clause):
            result.preferences["示例语言"] = LANGUAGES[example[1].lower()]
        elif style and re.search("以后|今后|后续|默认|喜欢|希望|偏好|习惯", clause):
            key = "回复语言" if style[1] in ("简体中文", "中文", "英文") else "讲解方式"
            result.preferences[key] = style[1]
        elif (progress and re.search(r"\w", progress[2])
              and not re.search(r"为什么|怎么|什么|是否|[吗呢么]|这个|那个|这一|刚才|请|但是|还是|不对|错了", progress[2])):
            topic = progress[2].strip()
            status = ("待复习" if progress[1].startswith(("没", "不")) else
                      "熟悉" if progress[1] == "熟悉" else "已掌握")
            result.progress[normalize(topic)] = {"topic": topic, "status": status}
        else:
            remaining.append(part)
    result.question = "".join(remaining).strip("，,。；;！! \n") if result.preferences or result.progress else text
    return result


def history_question(text):
    info = signals(text)
    # 保留“我不懂 X”对应的实际讲解，后续掌握 X 时不再复述旧的困难标签。
    topics = [item["topic"] for item in info.progress.values() if item["status"] == "待复习"]
    return for_model(" ".join([*topics, info.question]).strip())


def progress_text(state):
    topics = list(state.get("progress", {}).values())
    return "；".join(status + " " + "、".join(items)
                    for status in ("待复习", "已掌握", "熟悉")
                    if (items := [item["topic"] for item in reversed(topics) if item["status"] == status]))


def failed(answer):
    return bool(re.search(r"证据不足|未完成|达到调用上限|无法确认|请提供视频并开启", answer))


def digest(question, answer):
    """每轮提取一句与提问最相关的回答，并保留与原始轮次的对应关系。"""
    q = history_question(question)
    a = for_model(answer)
    if not q or not a or failed(a) or "已生成交互演示" in a:
        return None
    keys = keywords(normalize(q))
    sentence = excerpt(a[:6000], keys)
    if not sentence.strip():
        return None
    return clip(" ".join(q.split()), 100), clip(" ".join(sentence.split()), 160)


class Archive:
    """问答摘录与倒排索引，与原始问答使用同一事务及会话范围。"""
    def __init__(self, db, scope):
        self.db, self.scope = db, scope
        db.executescript("""
            CREATE TABLE IF NOT EXISTS extracts (
                turn INTEGER PRIMARY KEY, media TEXT, session TEXT, question TEXT, answer TEXT
            );
            CREATE INDEX IF NOT EXISTS extract_scope ON extracts(media,session,turn);
            CREATE TABLE IF NOT EXISTS extract_terms (
                media TEXT, session TEXT, term TEXT, turn INTEGER,
                PRIMARY KEY(media,session,term,turn)
            ) WITHOUT ROWID;
        """)

    def sync(self):
        # 新版首次打开旧库时补齐缺失的摘录。最近两轮交给原始对话窗口。
        cursor = self.db.execute("SELECT MAX(turn) FROM extracts WHERE media=? AND session=?",
                                 self.scope).fetchone()[0] or 0
        rows = self.db.execute("""SELECT id,question,answer FROM turns
            WHERE media=? AND session=? AND id>? AND id < (
                SELECT id FROM turns WHERE media=? AND session=? ORDER BY id DESC LIMIT 1 OFFSET 1
            ) ORDER BY id""", (*self.scope, cursor, *self.scope))
        for turn, q, a in rows:
            short_q, short_a = digest(q, a) or ("", "")
            self.db.execute("INSERT INTO extracts VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING",
                            (turn, *self.scope, short_q, short_a))
            terms = keywords(normalize(short_q + " " + short_a))
            self.db.executemany("INSERT INTO extract_terms VALUES(?,?,?,?) ON CONFLICT DO NOTHING",
                                [(*self.scope, key, turn) for key in terms])

    def find(self, query="", limit=6, before=None):
        args = [*self.scope, before if before is not None else 2**63 - 1]
        if query:
            keys = sorted(keywords(normalize(query[:400])))[:64]
            if not keys:
                return []
            slots = ",".join("?" for _ in keys)
            return self.db.execute(f"""SELECT e.turn,e.question,e.answer FROM extract_terms t
                JOIN extracts e ON e.turn=t.turn
                WHERE t.media=? AND t.session=? AND t.turn<? AND t.term IN ({slots})
                GROUP BY t.turn,e.turn,e.question,e.answer ORDER BY count(*) DESC, t.turn DESC LIMIT ?""",
                                   (*args, *keys, limit)).fetchall()
        return self.db.execute("""SELECT turn,question,answer FROM extracts
            WHERE media=? AND session=? AND turn<? AND question!=''
            ORDER BY turn DESC LIMIT ?""", (*args, limit)).fetchall()

    def clear(self):
        self.db.execute("DELETE FROM extract_terms WHERE media=? AND session=?", self.scope)
        self.db.execute("DELETE FROM extracts WHERE media=? AND session=?", self.scope)
