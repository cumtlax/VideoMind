"""会话事务及长期记忆向量检索。"""
from contextlib import contextmanager

from videomind.database import database_errors, pool
from videomind.embedding import REVISION, E5_REVISION
from videomind.retrieval import fuse


class Postgres:
    def __init__(self, scope):
        self.scope = scope
        self.pool = pool()
        with database_errors():
            self.conn = self.pool.getconn()
            if not scope[1]:
                # 未命名会话使用 PostgreSQL 临时表。归还连接前销毁，避免污染下一位用户。
                try:
                    with self.conn.transaction():
                        self.conn.execute("SET search_path TO pg_temp, public")
                        for table in ("turns", "notes", "pending", "study", "extracts",
                                      "extract_terms", "memory_vectors"):
                            self.conn.execute(f"CREATE TEMP TABLE {table} (LIKE videomind.{table} INCLUDING ALL)")
                        self.conn.execute("ALTER TABLE memory_vectors ADD FOREIGN KEY(turn) "
                                          "REFERENCES extracts(turn) ON DELETE CASCADE")
                except BaseException:
                    self.close()
                    raise

    def close(self):
        with database_errors():
            try:
                if not self.scope[1] and not self.conn.closed:
                    self.conn.execute("DISCARD TEMP")
                    self.conn.execute("SET search_path TO videomind, public")
            except BaseException:
                self.conn.close()
                raise
            finally:
                self.pool.putconn(self.conn)

    def __enter__(self):
        self.tx = self.transaction()
        return self.tx.__enter__()

    def __exit__(self, *args):
        return self.tx.__exit__(*args)

    @contextmanager
    def transaction(self):
        with database_errors(), self.conn.transaction():
            # 同一视频和会话串行更新，防止并发写入遗漏归档或覆盖进度。
            self.conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                              ("|".join(self.scope),))
            yield self

    def execute(self, sql, params=()):
        with database_errors():
            return self.conn.execute(sql, params)

    def executemany(self, sql, rows):
        with database_errors(), self.conn.cursor() as cursor:
            cursor.executemany(sql, rows)

    def semantic(self, query, encoder):
        model = E5_REVISION + ":mean-v1" if encoder.multilingual else REVISION + ":cls-v1"
        prefix = "query: " if encoder.multilingual else "为这个句子生成表示以用于检索相关文章："
        passage = "passage: " if encoder.multilingual else ""
        # 只为有效摘录增量补向量。模型切换后不混用不同维度的向量。
        latest = self.execute("SELECT MAX(turn) FROM extracts WHERE media=%s AND session=%s AND question!=''",
                              self.scope).fetchone()[0]
        if latest is None:
            return []
        # 按轮次向前翻页，避免每批从最新记录重新扫描。
        while rows := self.execute("""
            SELECT e.turn,e.question,e.answer FROM extracts e
            WHERE e.media=%s AND e.session=%s AND e.question!='' AND e.turn<=%s
              AND NOT EXISTS (SELECT 1 FROM memory_vectors v WHERE v.turn=e.turn AND v.model=%s)
            ORDER BY e.turn DESC LIMIT 32""", (*self.scope, latest, model)).fetchall():
            latest = rows[-1][0] - 1
            matrix = encoder.encode([passage + q + "\n" + a for _, q, a in rows])
            with self:
                self.executemany("""
                    INSERT INTO memory_vectors(turn,model,embedding)
                    SELECT turn,%s,%s FROM extracts WHERE turn=%s AND media=%s AND session=%s
                    ON CONFLICT DO NOTHING""",
                    [(model, vector, turn, *self.scope)
                     for (turn, _, _), vector in zip(rows, matrix, strict=True)])
        vector = encoder.encode([prefix + query[:400]])[0]
        hits = self.execute("""
            SELECT e.turn,e.question,e.answer, v.embedding <=> %s AS distance
            FROM extracts e JOIN memory_vectors v ON v.turn=e.turn
            WHERE e.media=%s AND e.session=%s AND v.model=%s
            ORDER BY distance, e.turn DESC LIMIT 20""", (vector, *self.scope, model)).fetchall()
        threshold = 0.84 if encoder.multilingual else 0.5
        return [(i, q, a) for i, q, a, distance in hits if 1 - distance >= threshold]


def recall(archive, query, encoder, limit=3):
    lexical = archive.find(query, limit=20)
    semantic = archive.db.semantic(query, encoder)
    by_id = {i: (i, q, a) for i, q, a in lexical + semantic}
    ranked = fuse([i for i, *_ in lexical], [i for i, *_ in semantic])
    result, seen = [], set()
    for i in ranked:
        _, question, _ = by_id[i]
        if question not in seen:
            result.append(by_id[i])
            seen.add(question)
            if len(result) == limit:
                break
    return result
