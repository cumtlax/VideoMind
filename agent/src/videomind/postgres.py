"""PostgreSQL 命名会话。仅在显式选择 postgres 时导入可选驱动。"""
from contextlib import contextmanager
import os

from videomind.embedding import REVISION, E5_REVISION
from videomind.retrieval import fuse


@contextmanager
def database_errors(driver):
    try:
        yield
    except driver.Error as exc:
        # 服务端报错可能含连接信息、SQL 参数或完整的用户输入。
        raise ValueError(f"PostgreSQL 记忆操作失败（{exc.sqlstate or type(exc).__name__}），"
                         "请检查连接、vector 扩展和 videomind 模式权限。") from None


class Postgres:
    """共享 SQLite 的固定 SQL 模板，参数始终独立传给驱动。"""
    def __init__(self, scope, dsn=None):
        dsn = dsn or os.getenv("VIDEOMIND_POSTGRES_DSN")
        if not dsn:
            raise ValueError("请设置 VIDEOMIND_POSTGRES_DSN")
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError:
            raise ValueError("请安装 videomind-agent[postgres] 依赖") from None
        self.scope = scope
        self.driver = psycopg
        with database_errors(psycopg):
            self.conn = psycopg.connect(dsn, autocommit=True, connect_timeout=6)
            try:
                with self.conn.transaction():
                    self.conn.execute("SELECT pg_advisory_xact_lock(15770015)")
                    if not self.conn.execute("SELECT to_regnamespace('videomind')").fetchone()[0]:
                        self.conn.execute("CREATE SCHEMA videomind")
                    self.conn.execute("SET search_path TO videomind, public")
                    if not self.conn.execute("SELECT to_regtype('public.vector')").fetchone()[0]:
                        raise ValueError("请先在目标数据库执行 CREATE EXTENSION vector WITH SCHEMA public")
                    register_vector(self.conn)
            except BaseException:
                self.close()
                raise

    def close(self):
        self.conn.close()

    def __enter__(self):
        self.tx = self.transaction()
        return self.tx.__enter__()

    def __exit__(self, *args):
        return self.tx.__exit__(*args)

    @contextmanager
    def transaction(self):
        with database_errors(self.driver), self.conn.transaction():
            # 同一视频和会话串行更新，防止并发写入遗漏归档或覆盖进度。
            self.conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                              ("|".join(self.scope),))
            yield self

    def executescript(self, sql):
        sql = (sql.replace("id INTEGER PRIMARY KEY", "id BIGSERIAL PRIMARY KEY")
               .replace("turn INTEGER", "turn BIGINT").replace(" WITHOUT ROWID", ""))
        with database_errors(self.driver), self.conn.transaction():
            self.conn.execute("SELECT pg_advisory_xact_lock(15770015)")
            self.conn.execute(sql)

    def execute(self, sql, params=()):
        with database_errors(self.driver):
            return self.conn.execute(sql.replace("?", "%s"), params)

    def executemany(self, sql, rows):
        with database_errors(self.driver), self.conn.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), rows)

    def setup_vectors(self):
        self.executescript("""
            CREATE TABLE IF NOT EXISTS memory_vectors (
                turn BIGINT REFERENCES extracts(turn) ON DELETE CASCADE,
                model TEXT NOT NULL, embedding public.vector NOT NULL,
                PRIMARY KEY(turn, model)
            );
        """)

    def semantic(self, query, encoder):
        model = E5_REVISION + ":mean-v1" if encoder.multilingual else REVISION + ":cls-v1"
        prefix = "query: " if encoder.multilingual else "为这个句子生成表示以用于检索相关文章："
        passage = "passage: " if encoder.multilingual else ""
        # 只为有效摘录增量补向量。模型切换后不混用不同维度的向量。
        latest = self.execute("SELECT MAX(turn) FROM extracts WHERE media=? AND session=? AND question!=''",
                              self.scope).fetchone()[0]
        if latest is None:
            return []
        # 按轮次向前翻页，避免每批从最新记录重新扫描。
        while rows := self.execute("""
            SELECT e.turn,e.question,e.answer FROM extracts e
            WHERE e.media=? AND e.session=? AND e.question!='' AND e.turn<=?
              AND NOT EXISTS (SELECT 1 FROM memory_vectors v WHERE v.turn=e.turn AND v.model=?)
            ORDER BY e.turn DESC LIMIT 32""", (*self.scope, latest, model)).fetchall():
            latest = rows[-1][0] - 1
            matrix = encoder.encode([passage + q + "\n" + a for _, q, a in rows])
            with self:
                self.executemany("""
                    INSERT INTO memory_vectors(turn,model,embedding)
                    SELECT turn,?,? FROM extracts WHERE turn=? AND media=? AND session=?
                    ON CONFLICT DO NOTHING""",
                    [(model, vector, turn, *self.scope)
                     for (turn, _, _), vector in zip(rows, matrix, strict=True)])
        vector = encoder.encode([prefix + query[:400]])[0]
        hits = self.execute("""
            SELECT e.turn,e.question,e.answer, v.embedding <=> ? AS distance
            FROM extracts e JOIN memory_vectors v ON v.turn=e.turn
            WHERE e.media=? AND e.session=? AND v.model=?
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
