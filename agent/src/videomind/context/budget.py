"""配置是输入上限，模型总窗口另扣输出预留。"""

import os
from dataclasses import dataclass

from videomind.config import setting
from videomind.context.tokens import ContextBudget, message_cost


@dataclass(frozen=True)
class Policy:
    mode: str
    threshold: float
    tokens: int
    chars: int
    limit: int

    @classmethod
    def load(cls):
        mode = os.getenv("VIDEOMIND_COMPRESSION_MODE", "auto").strip().lower()
        if mode not in ("auto", "manual", "off"):
            raise ValueError("VIDEOMIND_COMPRESSION_MODE 仅支持 auto、manual、off")
        threshold = 0.8
        if mode == "auto":
            try:
                threshold = float(os.getenv("VIDEOMIND_COMPRESSION_THRESHOLD", "0.8"))
            except ValueError:
                threshold = 0
            if not 0 < threshold <= 1:
                raise ValueError("VIDEOMIND_COMPRESSION_THRESHOLD 需大于 0 且不超过 1")
        cap = min(1000000, setting("CONTEXT_TOKENS", 1000000, 1024))
        window = setting("MODEL_CONTEXT_TOKENS", cap, 1024)
        limit = min(cap, window - setting("MAX_OUTPUT_TOKENS", 8192, 1))
        if limit < 1024:
            raise ValueError("模型窗口扣除输出预留后不足 1024 tokens，请检查 .env")
        return cls(mode, threshold, setting("HISTORY_TOKENS", 32000), setting("HISTORY_CHARS", 30000), limit)

    def budget(self):
        return ContextBudget(self.limit)

    def enabled(self):
        return self.tokens > 0 and self.chars > 0

    def triggered(self, messages, base, available):
        used = sum(message_cost(m) for m in messages)
        chars = sum(len(m.content) for m in messages)
        return (
            self.mode == "auto"
            and self.enabled()
            and max(used / self.tokens, chars / self.chars, (used + base) / available) >= self.threshold
        )
