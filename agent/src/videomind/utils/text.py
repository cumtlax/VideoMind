from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=1)
def _converter():
    return OpenCC("t2s")


def simplified(text):
    return _converter().convert(text) if not text.isascii() else text
