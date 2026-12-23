"""归档保留原始轮次，全文倒排命中后按当前问题提取展示片段。"""

from videomind.rag.tokenization import keywords, normalize


class Archive:
    def __init__(self, db, scope, digest, clean, snippet):
        self.db, self.scope = db, scope
        self.digest, self.clean, self.snippet = digest, clean, snippet

    def sync(self):
        # 按会话增量补建旧版索引。事务内更新，失败后可重试，最近两轮由对话窗口处理。
        rows = self.db.execute(
            """
            SELECT t.id,coalesce(t.topic,t.question),t.answer,e.turn FROM turns t
            LEFT JOIN extracts e ON e.turn=t.id
            WHERE t.media=%s AND t.session=%s AND t.disputed_by IS NULL
              AND e.full_index IS NOT TRUE AND t.id < (
                SELECT id FROM turns WHERE media=%s AND session=%s AND disputed_by IS NULL
                ORDER BY id DESC LIMIT 1 OFFSET 1)
            ORDER BY t.id""",
            (*self.scope, *self.scope),
        )
        for turn, q, a, previous in rows:
            short_q, short_a = self.digest(q, a) or ("", "")
            if previous is not None:
                self.db.drop_index(turn)
            self.db.execute(
                """INSERT INTO extracts(turn,media,session,question,answer,full_index)
                               VALUES(%s,%s,%s,%s,%s,true)""",
                (turn, *self.scope, short_q, short_a),
            )
            if short_q:
                keys = keywords(normalize(short_q + " " + self.clean(a)))
                self.db.execute(
                    """INSERT INTO extract_terms(media,session,term,turn)
                                   SELECT %s,%s,unnest(%s::text[]),%s""",
                    (*self.scope, [k for k in keys if len(k) <= 128], turn),
                )

    def find(self, query="", limit=6, before=None):
        args = [*self.scope, before if before is not None else 2**63 - 1]
        if not query:
            return self.db.execute(
                """SELECT turn,question,answer FROM extracts
                WHERE media=%s AND session=%s AND turn<%s AND question!=''
                ORDER BY turn DESC LIMIT %s""",
                (*args, limit),
            ).fetchall()
        keys = set(sorted(keywords(normalize(query[:400])))[:64])
        if not keys:
            return []
        rows = self.db.execute(
            """
            WITH matched AS (
                SELECT turn,count(*) AS hits FROM extract_terms
                WHERE media=%s AND session=%s AND turn<%s AND term=ANY(%s)
                GROUP BY turn ORDER BY hits DESC,turn DESC LIMIT %s)
            SELECT e.turn,e.question,e.answer,t.answer FROM matched m
            JOIN extracts e USING(turn) JOIN turns t ON t.id=e.turn
            WHERE t.disputed_by IS NULL ORDER BY m.hits DESC,e.turn DESC""",
            (*args, list(keys), limit),
        )
        result = []
        for turn, q, short, raw in rows:
            body = self.clean(raw)
            answer = self.snippet(body, keys) if keys & keywords(normalize(body)) else short
            result.append((turn, q, answer))
        return result

    def clear(self):
        self.db.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s", self.scope)
        self.db.execute("DELETE FROM extracts WHERE media=%s AND session=%s", self.scope)
