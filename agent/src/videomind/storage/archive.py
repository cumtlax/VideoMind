"""问答摘要的增量归档和倒排查询，复用会话事务。"""
from videomind.rag.tokenization import keywords, normalize


class Archive:
    """问答摘录与倒排索引，与原始问答使用同一事务及会话范围。"""
    def __init__(self, db, scope, digest):
        self.digest = digest
        self.db, self.scope = db, scope

    def sync(self):
        # 新版首次打开旧库时补齐缺失的摘录。最近两轮交给原始对话窗口。
        cursor = self.db.execute("SELECT MAX(turn) FROM extracts WHERE media=%s AND session=%s",
                                 self.scope).fetchone()[0] or 0
        rows = self.db.execute("""SELECT id,question,answer FROM turns
            WHERE media=%s AND session=%s AND id>%s AND id < (
                SELECT id FROM turns WHERE media=%s AND session=%s ORDER BY id DESC LIMIT 1 OFFSET 1
            ) ORDER BY id""", (*self.scope, cursor, *self.scope))
        for turn, q, a in rows:
            short_q, short_a = self.digest(q, a) or ("", "")
            self.db.execute("INSERT INTO extracts VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                            (turn, *self.scope, short_q, short_a))
            terms = keywords(normalize(short_q + " " + short_a))
            self.db.executemany("INSERT INTO extract_terms VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                                [(*self.scope, key, turn) for key in terms])

    def find(self, query="", limit=6, before=None):
        args = [*self.scope, before if before is not None else 2**63 - 1]
        if query:
            keys = sorted(keywords(normalize(query[:400])))[:64]
            if not keys:
                return []
            slots = ",".join("%s" for _ in keys)
            return self.db.execute(f"""SELECT e.turn,e.question,e.answer FROM extract_terms t
                JOIN extracts e ON e.turn=t.turn
                WHERE t.media=%s AND t.session=%s AND t.turn<%s AND t.term IN ({slots})
                GROUP BY t.turn,e.turn,e.question,e.answer ORDER BY count(*) DESC, t.turn DESC LIMIT %s""",
                                   (*args, *keys, limit)).fetchall()
        return self.db.execute("""SELECT turn,question,answer FROM extracts
            WHERE media=%s AND session=%s AND turn<%s AND question!=''
            ORDER BY turn DESC LIMIT %s""", (*args, limit)).fetchall()

    def clear(self):
        self.db.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s", self.scope)
        self.db.execute("DELETE FROM extracts WHERE media=%s AND session=%s", self.scope)
