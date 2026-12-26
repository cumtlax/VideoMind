"""字幕与检索词的规范化和分词，原始字幕保留用于引用。"""
import re

from videomind.utils import simplified

FILLER = {"a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which", "why", "with", "you"}
HESITATION = re.compile(r"(?:uh+|um+|erm+|嗯+|呃+|啊+)[.,，。!?… ]*")


def normalize(text):
    return " ".join(simplified(text).lower().split())


def keywords(text):
    return set(terms(text)) - FILLER


def word_forms(term):
    """只尝试索引中实际存在的英语词形，保留数字、缩写和代码标识符。"""
    if not re.fullmatch("[a-z]{4,}", term):
        return ()
    base = re.sub(r"(?<!s)s$|ing$|ed$", "", term)
    if len(base) < 3:
        return ()
    return (base, base + "s", base + "ing", base + "ed")


def variants(key):
    return {key, *word_forms(key)}


def terms(text):
    for word in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text.lower()):
        if word.isascii() or len(word) == 1:
            yield word
        else:
            for i in range(len(word)-1):
                yield word[i:i+2]
