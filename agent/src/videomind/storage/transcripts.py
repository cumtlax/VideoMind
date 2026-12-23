"""按媒体指纹和分段编号保存字幕。空分段也记录完成状态。"""
from videomind.storage.database import connection
from videomind.video.media import Cue


class TranscriptStore:
    def __init__(self, media, name, kind, duration, parts):
        self.media = media
        with connection() as conn:
            conn.execute("""INSERT INTO videos(media,name,kind,duration,parts)
                            VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                         (media, name, kind, duration, parts))

    def save(self, part, cues):
        with connection() as conn, conn.transaction():
            added = conn.execute("""INSERT INTO transcript_parts(media,part) VALUES (%s,%s)
                                    ON CONFLICT DO NOTHING RETURNING part""",
                                 (self.media, part)).fetchone()
            if not added:
                return
            with conn.cursor().copy("COPY subtitles(media,part,ordinal,cue,start_sec,end_sec,body) FROM STDIN") as copy:
                for i, cue in enumerate(cues):
                    copy.write_row((self.media, part, i, cue.id, cue.start, cue.end, cue.text))

    def read(self, numbers):
        parts = {}
        with connection() as conn:
            rows = conn.execute("""
                SELECT p.part,s.cue,s.start_sec,s.end_sec,s.body
                FROM transcript_parts p LEFT JOIN subtitles s USING(media,part)
                WHERE p.media=%s AND p.part=ANY(%s)
                ORDER BY p.part,s.ordinal""", (self.media, list(numbers)))
            for part, cue, start, end, text in rows:
                block = parts.setdefault(part, [])
                if cue is not None:
                    block.append(Cue(cue, start, end, text))
        return {part: tuple(block) for part, block in parts.items()}
