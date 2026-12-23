from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=1)
def _converter():
    # 先处理台湾常见异体与词组（如“接著”），保留“著作”等原有用法。
    return OpenCC("tw2s")


def simplified(text):
    return _converter().convert(text) if not text.isascii() else text
