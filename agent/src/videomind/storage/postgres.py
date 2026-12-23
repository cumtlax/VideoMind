"""会话事务和匿名临时表。"""
from contextlib import contextmanager

from videomind.storage.database import database_errors, pool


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
                                      "extract_terms", "memory_vectors", "memory_passages"):
                            self.conn.execute(f"CREATE TEMP TABLE {table} (LIKE videomind.{table} INCLUDING ALL)")
                        for table in ("memory_vectors", "memory_passages"):
                            self.conn.execute(f"ALTER TABLE {table} ADD FOREIGN KEY(turn) "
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
