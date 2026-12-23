"""同一会话的来源清单。序号按首次打开排序，最近访问顺序单独记录。"""
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from videomind.storage.database import connection


@dataclass(frozen=True)
class Entry:
    source: str
    subtitle: str | None
    title: str

    @property
    def restorable(self):
        # 不把第三方签名下载链接或访问令牌持久化。
        if not self.source.startswith(("http://", "https://")):
            return True
        url = urlsplit(self.source)
        return not url.fragment and (not url.query or (
            (url.hostname == "www.youtube.com" and url.path == "/watch"
             and bool(re.fullmatch(r"v=[\w-]{11}", url.query)))
            or (url.hostname == "www.bilibili.com" and url.path.startswith("/video/")
                and url.query.startswith("p=") and url.query[2:].isdigit())
        ))


class Library:
    def __init__(self, session):
        self.name = (session or "").strip()
        self.items = {}
        self.recent = []
        if self.name:
            with connection() as db:
                rows = db.execute(
                    "SELECT source, subtitle, title, touched FROM session_videos WHERE session=%s ORDER BY id",
                    (self.name,),
                ).fetchall()
            self.items = {src: Entry(src, sub, title) for src, sub, title, _ in rows}
            self.recent = [row[0] for row in sorted(rows, key=lambda r: r[3], reverse=True)]

    def visit(self, entry):
        if self.name and entry.restorable:
            with connection() as db:
                db.execute(
                    """INSERT INTO session_videos(session,source,subtitle,title) VALUES (%s,%s,%s,%s)
                    ON CONFLICT(session,source) DO UPDATE SET subtitle=excluded.subtitle,
                    title=excluded.title,touched=clock_timestamp()""",
                    (self.name, entry.source, entry.subtitle, entry.title),
                )
        self.items[entry.source] = entry
        self.recent = [entry.source] + [s for s in self.recent if s != entry.source]

    def listing(self):
        return "\n".join(
            f"{'*' if src == self.recent[0] else ' '} {i}. {entry.title}"
            for i, (src, entry) in enumerate(self.items.items(), 1)
        ) or "当前会话还没有视频。"

    def find(self, key):
        if key.isdecimal() and len(key) <= 8 and 1 <= int(key) <= len(self.items):
            return list(self.items.values())[int(key)-1]
        matches = [item for item in self.items.values() if key and key.casefold() in item.title.casefold()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError("无法唯一确定视频，请用 /videos 查看编号，再输入 /switch 编号。")

    def previous(self):
        if len(self.recent) < 2:
            raise ValueError("当前会话还没有第二个视频。")
        return self.items[self.recent[1]]
