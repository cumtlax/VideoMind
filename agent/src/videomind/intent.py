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
CONTINUE = re.compile(r"(?:请|帮我|请帮我)?(?:继续|接着|接续|恢复)(?:昨天|今天|上次|刚才|之前|没看完|的|从断点|往下|后面|视频|课程|内容|看|分析|学习|学|讲解?|播放|一下|部分|吧|这个|那个|没学完)*[。！!？?]*$")
COMPARE = re.compile(r"(?:比较|对比).*(?:两[个部节者]|这俩|两段|视频.{0,30}视频)|(?:视频.{0,30}视频|两[个部节者]|两段).*(?:区别|差别|不同|对比|比较|异同)")
GENERAL = re.compile(r"^(?:你好|嗨|谢谢|你是谁|你能做什么|你有什么功能|闲聊|聊聊别的|与视频无关|不谈视频|不看视频|/chat\b)")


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
    question = (line[:hit.start()] + " " + line[hit.end():]).strip(" ，。：:；,.“”\"'()（）")
    question = re.sub(r"[，, ]*(?:视频的?)?(?:地址|链接|路径)(?:是|为)?$", "", question).strip()
    if re.fullmatch(r"(?:请你?|帮我|再|麻烦|一下|看看|看|分析|总结|概括|下|这个|这段|该|一个|视频|课程|本地|在线|\s)+", question):
        question = "请概括整个视频的主要内容"
    return source, question


def reference(line, library):
    if line == "/switch":
        raise ValueError("请用 /switch 编号 或 /switch 标题。")
    if line.startswith("/switch "):
        return library.find(line[8:].strip()), ""
    current = re.fullmatch(r"(?:回到|切回|返回)(?:刚才|上次|之前)?的?(?:这个)?视频[，, ]*(.*)", line)
    if current and library.recent:
        return library.items[library.recent[0]], current[1]
    previous = re.search(r"(?:上一个|上一部|前一个|刚才那个)视频", line)
    numbered = re.search(r"第\s*([一二三四五六七八九\d]+)\s*[个部]视频", line)
    if previous:
        entry, match = library.previous(), previous
    elif numbered:
        number = numbered[1]
        if len(number) == 1 and not number.isdecimal():
            number = str("一二三四五六七八九".index(number)+1)
        entry, match = library.find(number), numbered
    else:
        named = re.search(r"(?:回到|切换到|切回|返回|刚才|之前|上次|那个|关于)\s*(?:刚才|之前|上次)?(?:的|那个)?\s*([^，。？！,]{1,40}?)\s*(?:的)?视频", line)
        if not named:
            named = re.search(r"([A-Za-z][A-Za-z0-9+.#-]*)\s*(?:的)?视频", line)
        if not named or named[1].strip() in ("这个", "的", "那个", "没看完的"):
            return None, line
        entry, match = library.find(named[1].strip().removesuffix("的").strip()), named
    tail = line[match.end():].strip(" ，。！,")
    if not tail and not re.search("讲了什么|分析|概括|总结|继续|解释|为什么|怎么", line[:match.start()]):
        return entry, ""
    return entry, tail if CONTINUE.fullmatch(tail) else line[:match.start()] + "这个视频" + tail
