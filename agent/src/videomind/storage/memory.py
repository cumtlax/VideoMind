"""按当前媒体和会话访问问答、备注、学习状态和断点。"""

import json

from videomind.storage.postgres import Postgres


class MemoryStore(Postgres):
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

    def insert_turn(self, question, answer, job):
        if job:
            self.execute("DELETE FROM pending WHERE media=%s AND session=%s AND job=%s", (*self.scope, job))
        self.execute(
            "INSERT INTO turns(media,session,question,answer) VALUES(%s,%s,%s,%s)",
            (*self.scope, question, answer),
        )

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
            """SELECT id,question,answer FROM turns WHERE media=%s AND session=%s
                             ORDER BY id DESC LIMIT 102""",
            self.scope,
        ).fetchall()

    def turn(self, number):
        return self.execute(
            "SELECT question,answer FROM turns WHERE media=%s AND session=%s AND id=%s", (*self.scope, number)
        ).fetchone()

    def delete_turn(self, number):
        args = (*self.scope, number)
        with self:
            self.execute("DELETE FROM extract_terms WHERE media=%s AND session=%s AND turn=%s", args)
            self.execute("DELETE FROM extracts WHERE media=%s AND session=%s AND turn=%s", args)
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
                "DELETE FROM study WHERE media=%s AND session=%s AND field IN ('preferences','progress')",
                self.scope,
            )
