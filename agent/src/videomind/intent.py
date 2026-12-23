"""仅从用户原始输入提取视频来源，模型和字幕不能指定要打开的文件。"""
import re
from pathlib import Path

from videomind.video.online import canonical_url

EXT = r"\.(?:mp4|mkv|webm|avi|mov|flv|m4v|mts|ts|m4a|mp3|wav|srt|wmv|mpeg|mpg|ogg|aac)(?![a-z0-9])"
SOURCE = re.compile(
    r"""https?://[^\s<>"'“”，。！？、；）】]+"""
    + r"""|["'“][^"'“”\r\n]+?""" + EXT + r"""["'”]"""
    + r"""|(?:[a-z]:[\\/]|(?:\.\.?|~)?[\\/]|[\w.-]+[\\/])[^<>"|?*\r\n，。！？]+?""" + EXT
    + r"|[\w.-]+" + EXT, re.I)


def extract_source(text):
    line = re.sub("[\u202a-\u202e\u2066-\u2069]", "", text)
    hits = list(SOURCE.finditer(line))
    if not hits:
        return None, text
    if len(hits) > 1:
        raise ValueError("请一次提供一个视频，再说“对比这两个视频”。")
    hit = hits[0]
    raw = hit[0].strip("\"'“”").rstrip(".,;)]")
    if raw.lower().startswith(("http://", "https://")):
        source = canonical_url(raw)
    else:
        path = Path(raw).expanduser()
        if not path.is_file():
            raise ValueError("找不到该文件，请提供完整路径，含空格时可加引号。")
        source = str(path.resolve())
    return source, line[:hit.start()] + "【本轮视频来源】" + line[hit.end():]
