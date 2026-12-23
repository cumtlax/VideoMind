"""按当前媒体和会话访问问答、备注、学习状态和断点。"""

import json

from videomind.storage.postgres import Postgres


class MemoryStore(Postgres):
    def for_media(self, scope):
        """匿名对话切换视频时共享临时表，只由最初的连接持有者释放。"""
        if self.scope[1] or scope[1]:
            raise ValueError("仅匿名会话可复用临时表")
        store = object.__new__(type(self))
        store.scope, store.conn, store.pool = scope, self.conn, self.pool
        return store

    def checkpoint(self, job):
        row = self.execute(
            "SELECT state FROM pending WHERE media=%s AND session=%s AND job=%s", (*self.scope, job)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def store(self, job, state):
        with self:
            self.execute(
                "INSERT INTO pending VALUES(%s,%s,%s,%s) "
                "ON CONFLICT(media,session,job) DO UPDATE SET state=excluded.state",
                (*self.scope, job, json.dumps(state, ensure_ascii=False)),
            )

    def insert_turn(self, question, answer, job, *, importance=1, topic=None):
        if job:
            self.execute("DELETE FROM pending WHERE media=%s AND session=%s AND job=%s", (*self.scope, job))
        return self.execute(
            """INSERT INTO turns(media,session,question,answer,importance,topic)
               VALUES(%s,%s,%s,%s,%s,%s) RETURNING id""",
            (*self.scope, question, answer, importance, topic),
        ).fetchone()[0]

    def active_turn(self, number=None):
        return self.execute(
            """SELECT id,coalesce(topic,question),answer FROM turns
               WHERE media=%s AND session=%s AND disputed_by IS NULL AND coalesce(topic,question) != ''
               AND (%s::bigint IS NULL OR id=%s) ORDER BY id DESC LIMIT 1""",
            (*self.scope, number, number),
        ).fetchone()

    def dispute(self, number, replacement):
        # 保留可审计原文，但同步撤下其派生索引。撤回纠错也不自动恢复旧结论。
        args = (*self.scope, number)
        self.execute(
            "UPDATE turns SET disputed_by=%s WHERE media=%s AND session=%s AND id=%s", (replacement, *args)
        )
        self.drop_index(number)
        self.execute("DELETE FROM pending WHERE media=%s AND session=%s", self.scope)
        self.execute("DELETE FROM study WHERE media=%s AND session=%s AND field='summary'", self.scope)

    def drop_index(self, number):
        args = (*self.scope, number)
        self.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s AND turn=%s", args)
        self.execute("DELETE FROM extracts WHERE media=%s AND session=%s AND turn=%s", args)

    def rank_metadata(self, numbers):
        if not numbers:
            return {}
        rows = self.execute(
            """
            SELECT id,importance,coalesce(extract(epoch from now()-created_at)/86400,0)
            FROM turns WHERE media=%s AND session=%s AND disputed_by IS NULL AND id=ANY(%s)""",
            (*self.scope, numbers),
        )
        return {i: (priority, max(0, float(days))) for i, priority, days in rows}

    def update_study(self, changes):
        self.executemany(
            "INSERT INTO study VALUES(%s,%s,%s,%s) "
            "ON CONFLICT(media,session,field) DO UPDATE SET data=excluded.data",
            [(*self.scope, k, json.dumps(v, ensure_ascii=False)) for k, v in changes.items()],
        )

    def profile(self):
        if not self.scope[1]:
            return ""
        row = self.execute("SELECT note FROM profiles WHERE session=%s", (self.scope[1],)).fetchone()
        return row[0] if row else ""

    def study(self):
        rows = self.execute("SELECT field,data FROM study WHERE media=%s AND session=%s", self.scope)
        return {k: json.loads(data) for k, data in rows}

    def note(self):
        row = self.execute("SELECT note FROM notes WHERE media=%s AND session=%s", self.scope).fetchone()
        return row[0] if row else ""

    def rows(self, limit):
        return self.execute(
            "SELECT question,answer FROM turns WHERE media=%s AND session=%s ORDER BY id DESC LIMIT %s",
            (*self.scope, limit),
        ).fetchall()

    def recent(self):
        return self.execute(
            """SELECT id,coalesce(topic,question),answer FROM turns WHERE media=%s AND session=%s AND disputed_by IS NULL
                             ORDER BY id DESC LIMIT 102""",
            self.scope,
        ).fetchall()

    def turn(self, number):
        return self.execute(
            "SELECT question,answer,disputed_by FROM turns WHERE media=%s AND session=%s AND id=%s",
            (*self.scope, number),
        ).fetchone()

    def delete_turn(self, number):
        args = (*self.scope, number)
        with self:
            self.drop_index(number)
            return self.execute("DELETE FROM turns WHERE media=%s AND session=%s AND id=%s", args).rowcount

    def set_profile(self, value):
        with self:
            if value is None:
                self.execute("DELETE FROM profiles WHERE session=%s", (self.scope[1],))
            else:
                self.execute(
                    "INSERT INTO profiles VALUES(%s,%s) ON CONFLICT(session) "
                    "DO UPDATE SET note=excluded.note",
                    (self.scope[1], value),
                )

    def set_note(self, value):
        with self:
            self.execute(
                "INSERT INTO notes VALUES(%s,%s,%s) ON CONFLICT(media,session) "
                "DO UPDATE SET note=excluded.note",
                (*self.scope, value),
            )

    def forget(self, clear):
        self.execute("DELETE FROM notes WHERE media=%s AND session=%s", self.scope)
        if clear:
            self.execute("DELETE FROM study WHERE media=%s AND session=%s", self.scope)
            self.execute("DELETE FROM pending WHERE media=%s AND session=%s", self.scope)
            self.execute("DELETE FROM turns WHERE media=%s AND session=%s", self.scope)
        else:
            self.execute(
                "DELETE FROM study WHERE media=%s AND session=%s AND field IN ('preferences','progress','cursor','chapter')",
                self.scope,
            )
