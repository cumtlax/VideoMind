"""pgvector 文本向量的批量读写与会话内余弦检索。"""

import numpy as np
from pgvector import Vector

from videomind.storage.database import connection


def cached_vectors(keys, dim):
    with connection() as conn:
        for start in range(0, len(keys), 400):
            rows = conn.execute(
                "SELECT key,embedding FROM subtitle_vectors WHERE key=ANY(%s)", (keys[start : start + 400],)
            )
            for key, vector in rows:
                if isinstance(vector, Vector):
                    vector = vector.to_numpy()
                if vector.shape == (dim,) and np.isfinite(vector).all():
                    yield key, vector


def store_vectors(rows):
    with connection() as conn, conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO subtitle_vectors VALUES(%s,%s)
            ON CONFLICT(key) DO UPDATE SET embedding=excluded.embedding""",
            rows,
        )


def missing_batches(db, model):
    latest = db.execute(
        "SELECT MAX(turn) FROM extracts WHERE media=%s AND session=%s AND question!=''", db.scope
    ).fetchone()[0]
    if latest is None:
        return
    # 按轮次向前翻页，避免每批从最新记录重新扫描。
    while rows := db.execute(
        """
        SELECT e.turn,e.question,e.answer,t.answer FROM extracts e JOIN turns t ON t.id=e.turn
        WHERE t.disputed_by IS NULL AND e.media=%s AND e.session=%s AND e.question!='' AND e.turn<=%s
          AND NOT EXISTS (SELECT 1 FROM memory_vectors v WHERE v.turn=e.turn AND v.model=%s)
        ORDER BY e.turn DESC LIMIT 32""",
        (*db.scope, latest, model),
    ).fetchall():
        latest = rows[-1][0] - 1
        yield rows


def remember_batch(db, model, rows, matrix, extra):
    with db:
        db.executemany(
            """
            INSERT INTO memory_vectors(turn,model,embedding)
            SELECT turn,%s,%s FROM extracts WHERE turn=%s AND media=%s AND session=%s
            ON CONFLICT DO NOTHING""",
            [(model, vector, turn, *db.scope) for (turn, *_), vector in zip(rows, matrix, strict=True)],
        )

        if extra:
            db.executemany(
                """
                INSERT INTO memory_passages(turn,model,ordinal,body,embedding)
                SELECT turn,%s,%s,%s,%s FROM extracts WHERE turn=%s AND media=%s AND session=%s
                ON CONFLICT DO NOTHING""",
                [(model, n, text, vector, turn, *db.scope) for turn, n, text, vector in extra],
            )


def nearest(db, model, vector):
    return db.execute(
        """
        WITH scores AS (
          SELECT e.turn,e.question,e.answer, v.embedding <=> %s AS distance
          FROM extracts e JOIN memory_vectors v ON v.turn=e.turn
          WHERE e.media=%s AND e.session=%s AND v.model=%s
          UNION ALL
          SELECT e.turn,e.question,v.body, v.embedding <=> %s AS distance
          FROM extracts e JOIN memory_passages v ON v.turn=e.turn
          WHERE e.media=%s AND e.session=%s AND v.model=%s
        ), best AS (
          SELECT DISTINCT ON (turn) * FROM scores ORDER BY turn,distance
        )
        SELECT * FROM best ORDER BY distance,turn DESC LIMIT 20""",
        (vector, *db.scope, model, vector, *db.scope, model),
    ).fetchall()
